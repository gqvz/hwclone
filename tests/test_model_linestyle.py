import numpy as np

from hwclone.model import LineStyle, fit_line_style
from hwclone.types import LineStyler, PenStroke, UnitSample


def rng(s=0):
    return np.random.default_rng(s)


def line(length=60.0, n=50):
    return np.stack([np.linspace(0, length, n), np.linspace(0, length * 0.2, n)], 1)


def test_protocol():
    assert isinstance(LineStyle.default(), LineStyler)


def test_render_endpoints_and_speed():
    st = LineStyle(overshoot_mm=0.3, hook_prob=0.0, break_prob_per_100mm=0.0)
    p = line()
    for seed in range(10):
        out = st.render(p, rng=rng(seed))
        assert len(out) == 1 and isinstance(out[0], PenStroke)
        s = out[0]
        assert np.linalg.norm(s.points[0] - p[0]) < 3.0 * 0.3 + 0.3 + 0.2
        assert np.linalg.norm(s.points[-1] - p[-1]) < 3.0 * 0.3 + 0.3 + 0.2
        assert s.speed is not None and s.speed.shape == (len(s.points),) and (s.speed > 0).all()
        assert s.pressure is None


def test_zero_noise_is_straight():
    st = LineStyle(wobble_amp_mm=0, overshoot_mm=0, hook_prob=0, break_prob_per_100mm=0)
    p = line()
    s = st.render(p, rng=rng())[0]
    np.testing.assert_allclose(s.points[0], p[0], atol=1e-9)
    np.testing.assert_allclose(s.points[-1], p[-1], atol=1e-9)
    v = (p[-1] - p[0]) / np.linalg.norm(p[-1] - p[0])
    d = (s.points - p[0]) @ np.array([-v[1], v[0]])
    assert np.abs(d).max() < 1e-9


def perp_rms(st, seed=0):
    p = np.stack([np.linspace(0, 100, 80), np.zeros(80)], 1)
    s = st.render(p, rng=rng(seed))[0].points
    return s[:, 1].std()


def test_wobble_amplitude_scales():
    base = dict(overshoot_mm=0, hook_prob=0, break_prob_per_100mm=0)
    small = np.mean([perp_rms(LineStyle(wobble_amp_mm=0.05, **base), s) for s in range(5)])
    big = np.mean([perp_rms(LineStyle(wobble_amp_mm=0.5, **base), s) for s in range(5)])
    assert big > 5 * small
    assert 0.1 < big < 1.0


def test_breaks_for_long_lines_only():
    st = LineStyle(break_prob_per_100mm=50.0, hook_prob=0.0)
    long_ = st.render(np.array([[0.0, 0], [200.0, 0]]), rng=rng())
    assert len(long_) > 1 and all((s.speed > 0).all() for s in long_)
    assert len(st.render(np.array([[0.0, 0], [10.0, 0]]), rng=rng())) == 1
    curve = st.render(np.array([[0.0, 0], [200.0, 0]]), rng=rng(), kind="curve")
    assert len(curve) == 1


def test_degenerate_inputs():
    st = LineStyle()
    assert st.render(np.zeros((0, 2)), rng=rng()) == []
    out = st.render(np.array([[1.0, 1.0]]), rng=rng())
    assert len(out) == 1 and (out[0].speed > 0).all()
    out = st.render(np.array([[1.0, 1.0], [1.0, 1.0]]), rng=rng())
    assert len(out) == 1


def test_speed_bell_shape():
    st = LineStyle(curvature_slowdown=0.0, overshoot_mm=0, hook_prob=0, wobble_amp_mm=0)
    s = st.render(line(80.0), rng=rng())[0]
    mid = s.speed[len(s.speed) // 2]
    assert mid > 2 * s.speed[0] and mid > 2 * s.speed[-1]


def test_json_roundtrip(tmp_path):
    st = LineStyle(wobble_amp_mm=0.33, hook_prob=0.5)
    assert LineStyle.from_json(st.to_json()) == st
    st.save(tmp_path / "ls.json")
    assert LineStyle.load(tmp_path / "ls.json") == st
    assert LineStyle.from_json('{"wobble_amp_mm": 0.2, "bogus": 1}').wobble_amp_mm == 0.2


def synth_units(amp, n=12, scale=2.6, seed=0):
    st = LineStyle(
        wobble_amp_mm=amp, wobble_corr_mm=10.0, overshoot_mm=0, hook_prob=0, break_prob_per_100mm=0
    )
    out = []
    for i in range(n):
        p = np.stack([np.linspace(0, 70 + 3 * i, 40), np.linspace(0, 10, 40)], 1)
        s = st.render(p, rng=rng(seed + i))[0].points / scale
        t = np.cumsum(np.linalg.norm(np.diff(s, axis=0, prepend=s[:1]), axis=1) * scale / 40.0)
        st4 = np.column_stack([s, t, np.full(len(s), np.nan)])
        out.append(UnitSample("-", "line", [st4], scale_mm=scale))
    return out


def test_fit_recovers_wobble_order_of_magnitude():
    for amp in (0.1, 0.4):
        fit = fit_line_style(synth_units(amp))
        assert amp / 3 < fit.wobble_amp_mm < amp * 3, (amp, fit.wobble_amp_mm)
        assert 1.0 <= fit.wobble_corr_mm < 60.0
        assert 15.0 < fit.speed_peak_mm_s < 120.0
    lo, hi = fit_line_style(synth_units(0.1)), fit_line_style(synth_units(0.4))
    assert hi.wobble_amp_mm > 2 * lo.wobble_amp_mm


def test_fit_fallback_and_curves_and_breaks():
    assert fit_line_style([]) == LineStyle.default()
    assert fit_line_style([UnitSample("a", "symbol", [line(5)])]) == LineStyle.default()
    # curves (arc), with explicit scale_mm
    th = np.linspace(0, np.pi, 200)
    arc = np.stack([30 * np.cos(th), 30 * np.sin(th)], 1) / 2.6
    fit = fit_line_style([UnitSample("c", "curve", [arc] * 3)], scale_mm=2.6)
    assert fit.wobble_amp_mm < 0.3  # smoothing bias on a clean arc stays small
    # multi-stroke line => breaks
    segs = [
        np.stack([np.linspace(a, a + 40, 30), np.zeros(30)], 1) / 2.6 for a in (0.0, 41.0, 82.0)
    ]
    fit = fit_line_style([UnitSample("l", "line", segs)], scale_mm=2.6)
    assert fit.break_prob_per_100mm > 0.5 and abs(fit.break_gap_mm - 1.0) < 0.3


def test_clamp_line_style_bounds():
    from hwclone.model.linestyle import LineStyle, clamp_line_style

    st = clamp_line_style(
        LineStyle(
            wobble_amp_mm=2.0, wobble_corr_mm=0.5, hook_size_mm=5.0, overshoot_mm=4.0,
            break_prob_per_100mm=9.0,
        )
    )  # fmt: skip
    assert st.wobble_amp_mm <= 0.2 and 6.0 <= st.wobble_corr_mm <= 30.0
    assert st.hook_size_mm <= 1.0 and st.overshoot_mm <= 1.0
    assert st.break_prob_per_100mm <= 2 * LineStyle().break_prob_per_100mm
