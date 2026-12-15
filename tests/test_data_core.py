import numpy as np
import pytest

from hwclone.data import (
    assign_text,
    clean_sample,
    clean_stroke,
    deslant,
    estimate_baseline_and_xheight,
    estimate_slant,
    load_exports,
    normalize_line,
    offsets_to_strokes,
    resample,
    split_lines,
    strokes_to_offsets,
)
from hwclone.data._synthetic import make_export, write_text
from hwclone.schema import load_export


def _stroke(points, **kw):
    d = {"id": 0, "pointer_type": "pen", "points": points, "pressure_reported": False}
    d.update(kw)
    return d


def test_load_exports_glob(tmp_path):
    import json

    for i in range(2):
        (tmp_path / f"e{i}.json").write_text(json.dumps(make_export(seed=i)))
    assert len(load_exports([str(tmp_path / "e*.json")])) == 2
    assert len(load_exports([tmp_path])) == 2
    with pytest.raises(FileNotFoundError):
        load_exports([str(tmp_path / "zzz*.json")])


def test_clean_stroke_dedupe():
    pts = np.array([[0, 0, 0, 0.5], [0.1, 0, 1, 0.5], [5, 0, 2, 0.5], [5.05, 0, 3, 0.5]])
    out = clean_stroke(pts)
    assert out.shape[0] == 2 and out[-1, 0] == 5.05
    assert clean_stroke(pts[:1]) is None


def test_px_to_mm_time_and_pressure():
    d = make_export(px_per_mm=4.0)
    d["sessions"][0]["device"]["px_per_mm"] = 8.0
    exp = load_export(d)
    s = exp.sessions[0].samples[0]
    cl = clean_sample(s, exp.sessions[0])
    raw = s.strokes[0].points
    np.testing.assert_allclose(cl[0][0, 0], raw[0][0] / 8.0)
    np.testing.assert_allclose(cl[0][0, 2], raw[0][2] / 1000.0)
    assert np.isnan(cl[0][:, 3]).all()  # pressure_reported False -> NaN (D-10)
    d["sessions"][0]["samples"][0]["strokes"][0]["pressure_reported"] = True
    exp = load_export(d)
    cl = clean_sample(exp.sessions[0].samples[0], exp.sessions[0])
    assert np.allclose(cl[0][:, 3], 0.5)


def test_palm_rejection_and_dots():
    palm = _stroke(
        [(10, 10, 0, 0.5), (60, 60, 10, 0.5)],
        pointer_type="touch",
        contact_w_px=80.0,
        contact_h_px=70.0,
    )
    finger_ok = _stroke(
        [(10, 10, 0, 0.5), (60, 60, 10, 0.5)], pointer_type="touch", contact_w_px=10.0
    )
    dot = _stroke([(100, 100, 0, 0.5), (100.1, 100.1, 5, 0.5), (100.2, 100, 9, 0.5)])
    tap1 = _stroke([(200, 200, 0, 0.5)])
    big_tap = _stroke([(300, 300, 0, 0.5)])
    d = make_export(extra_strokes=[palm, finger_ok, dot, tap1])
    n0 = len(d["sessions"][0]["samples"][0]["strokes"]) - 4
    exp = load_export(d)
    cl = clean_sample(exp.sessions[0].samples[0], exp.sessions[0])
    assert len(cl) == n0 + 3  # palm dropped; finger, dot and 1-point tap kept
    dots = [s for s in cl if len(s) == 1]
    assert len(dots) == 2  # collapsed 3-point jitter + 1-point tap
    d["sessions"][0]["palm_rejection"]["enabled"] = False
    exp = load_export(d)
    assert len(clean_sample(exp.sessions[0].samples[0], exp.sessions[0])) == n0 + 4
    del big_tap


def test_skipped_sample_is_empty():
    d = make_export()
    d["sessions"][0]["samples"][0]["status"] = "skipped"
    exp = load_export(d)
    assert clean_sample(exp.sessions[0].samples[0], exp.sessions[0]) == []


def _mm_lines(lines, **kw):
    exp = load_export(make_export(lines, **kw))
    s = exp.sessions[0].samples[0]
    return clean_sample(s, exp.sessions[0])


def test_dense_sloping_rows_with_late_corrections():
    rows = [
        [np.array([[x, y + 0.06 * x], [x + 6, y + 0.06 * x + 10]]) for x in range(0, 400, 15)]
        for y in (0, 30, 60, 90)
    ]
    dot = np.array([[300.0, 16.0]])
    lines = split_lines([s for row in rows for s in row] + [dot])
    assert [len(line) for line in lines] == [28, 27, 27, 27]
    assert lines[0][-1] is dot
    for original, line in zip(rows, lines, strict=True):
        assert all(a is b for a, b in zip(original, line[:27], strict=True))


def test_split_lines_with_descenders_and_dots():
    texts = ["gypsy jiggly pq", "tall hill dig", "ejection yay"]
    strokes = _mm_lines(texts, line_spacing_mm=9.0)
    lines = split_lines(strokes)
    assert len(lines) == 3
    sizes = [len(ln) for ln in lines]
    exp = []
    for t in texts:
        ss, _, _ = write_text(t)
        exp.append(len(ss))
    assert sizes == exp
    # drawing order preserved inside a line
    for ln in lines:
        ts = [s[0, 2] for s in ln]
        assert ts == sorted(ts)


def test_split_single_line_and_empty():
    assert split_lines([]) == []
    assert len(split_lines(_mm_lines(["hello jig"]))) == 1


def test_assign_text():
    lines = split_lines(_mm_lines(["alpha beta gamma", "delta eps zeta eta"]))
    assert assign_text(["a", "b"], "x", lines) == ["a", "b"]
    # mismatch -> heuristic using detected words
    out = assign_text(["only one"], "alpha beta gamma delta eps zeta eta", lines)
    assert out == ["alpha beta gamma", "delta eps zeta eta"]
    # counts of words not matching the ink -> proportional
    out = assign_text(None, "alpha beta gamma delta eps zeta eta theta", lines)
    assert len(out) == 2 and " ".join(out) == ("alpha beta gamma delta eps zeta eta theta")
    assert assign_text(None, "a  b", lines[:1]) == ["a b"]


def test_resample_uniform():
    s = np.column_stack([np.linspace(0, 10, 7), np.zeros(7), np.arange(7.0), np.full(7, np.nan)])
    r = resample(s, 1.0)
    assert len(r) == 11
    np.testing.assert_allclose(np.diff(r[:, 0]), 1.0)
    assert r[0, 2] == 0 and r[-1, 2] == 6 and np.isnan(r[:, 3]).all()
    assert len(resample(s[:1], 1.0)) == 1


@pytest.mark.parametrize("deg", [-12.0, 0.0, 10.0, 20.0])
def test_slant_recovery(deg):
    ss, _, _ = write_text("hello world tall lily", slant_deg=deg)
    est = np.rad2deg(estimate_slant(ss))
    assert abs(est - deg) < 2.0
    # deslant removes it
    flat = deslant(ss, np.deg2rad(est))
    assert abs(np.rad2deg(estimate_slant(flat))) < 2.0


@pytest.mark.parametrize("xh", [1.0, 2.6, 5.0])
def test_xheight_baseline_recovery(xh):
    ss, _, _ = write_text("good morning sunny day again", xh_mm=xh, baseline=3.0)
    base, h = estimate_baseline_and_xheight(ss)
    assert abs(h - xh) / xh < 0.15
    assert abs(base - 3.0) < 0.15 * xh


def test_normalize_line_scale_and_slant():
    xh = 2.6
    strokes = _mm_lines(["good morning sunny day"], xh_mm=xh, slant_deg=10.0)
    canon, info = normalize_line(strokes)
    assert abs(info.scale_mm - xh) / xh < 0.15
    assert abs(np.rad2deg(info.slant_rad) - 10.0) < 2.5
    allp = np.concatenate(canon)
    assert allp[:, 0].min() == pytest.approx(0.0, abs=1e-9)
    # y up, baseline ~0: ascenders positive, x-height ~1
    assert allp[:, 1].max() > 1.5
    assert abs(np.median(allp[:, 1]) - 0.5) < 0.3
    assert allp[:, 2].min() == pytest.approx(0.0)
    assert normalize_line([])[0] == []


def test_offsets_roundtrip():
    rng = np.random.default_rng(0)
    strokes = [np.cumsum(rng.normal(size=(n, 2)), axis=0) for n in (5, 1, 9)]
    off = strokes_to_offsets(strokes)
    assert off.dtype == np.float32 and off.shape == (15, 3)
    assert off[:, 2].tolist() == [0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 1]
    np.testing.assert_allclose(off[0, :2], strokes[0][0], rtol=1e-6)
    back = offsets_to_strokes(off)
    assert [len(b) for b in back] == [5, 1, 9]
    for a, b in zip(strokes, back, strict=True):
        np.testing.assert_allclose(a, b, atol=1e-4)
    np.testing.assert_array_equal(strokes_to_offsets(back), off)  # exact
    assert strokes_to_offsets([]).shape == (0, 3)
    assert offsets_to_strokes(np.zeros((0, 3), np.float32)) == []
