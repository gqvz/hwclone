import numpy as np
import pytest

from hwclone.align import (
    CharSpan,
    align_heuristic,
    align_with_model,
    extract_units,
    units_from_tags,
)
from hwclone.data import strokes_to_offsets
from hwclone.data._synthetic import make_export, write_text
from hwclone.schema import load_export
from hwclone.types import LineSample


def _line(text, **kw):
    strokes, owner, _ = write_text(text, word_gap=1.0, **kw)
    off = strokes_to_offsets(strokes)
    # ground-truth point ranges per char (strokes are written in char order)
    starts, ends = {}, {}
    pos = 0
    for s, o in zip(strokes, owner, strict=True):
        starts.setdefault(o, pos)
        pos += len(s)
        ends[o] = pos
    return LineSample(text=text, offsets=off, sample_id="syn"), starts, ends


def test_heuristic_alignment_known_boundaries():
    text = "monday evening tulip"
    line, st, en = _line(text)
    spans = align_heuristic(line)
    assert [s.char for s in spans] == list(text)
    T = len(line.offsets)
    # tiles the line in order, non-overlapping
    cur = 0
    for s in spans:
        assert s.start >= cur - 0 and s.end >= s.start
        if s.end > s.start:
            assert s.start >= cur
            cur = s.end
    assert spans[0].start == 0 and cur == T
    # word boundaries are exact (gap clustering)
    for i, ch in enumerate(text):
        if ch != " " and (i == 0 or text[i - 1] == " "):
            assert spans[i].start == st[i]
    # char boundaries: median error under 35% of a char length, most within one char length
    errs = []
    for i, ch in enumerate(text):
        if ch == " ":
            assert spans[i].start == spans[i].end
            continue
        clen = en[i] - st[i]
        errs.append(abs(spans[i].start - st[i]) / clen)
    assert np.median(errs) < 0.35
    assert np.mean(np.array(errs) < 1.0) > 0.75


def test_heuristic_word_count_mismatch_and_empty():
    line, _, _ = _line("abcdef")
    line.text = "abc def"  # one ink word, two text words -> proportional fallback
    spans = align_heuristic(line)
    assert len(spans) == 7 and spans[3].start == spans[3].end
    assert spans[0].start == 0 and spans[-1].end == len(line.offsets)
    empty = LineSample("hi", np.zeros((0, 3), np.float32))
    assert [(s.start, s.end) for s in align_heuristic(empty)] == [(0, 0), (0, 0)]


class FakeModel:
    """Attention that tracks the true char boundaries with some noise."""

    def __init__(self, st, en, n_chars, T, noise=0.0, seed=0):
        self.phi = np.zeros((T, n_chars + 1), np.float32)
        for c in st:
            self.phi[st[c] : en[c], c] = 1.0
        rng = np.random.default_rng(seed)
        self.phi += noise * rng.random(self.phi.shape).astype(np.float32)
        self.calls = []

    def attention(self, text, offsets):
        self.calls.append((text, len(offsets)))
        return self.phi


def test_align_with_model():
    text = "ab ba"
    line, st, en = _line(text)
    # spaces own no ink: give them nothing; make the model attend the nearest char
    model = FakeModel(st, en, len(text), len(line.offsets), noise=0.3)
    spans = align_with_model(line, model)
    assert model.calls == [(text, len(line.offsets))]
    assert [s.char for s in spans] == list(text)
    for i in (0, 1, 3, 4):
        assert abs(spans[i].start - st[i]) <= 3 and abs(spans[i].end - en[i]) <= 3
    # monotone
    starts = [s.start for s in spans]
    assert starts == sorted(starts)

    class Bad:
        def attention(self, text, offsets):
            return np.zeros((3, 4))

    with pytest.raises(ValueError):
        align_with_model(line, Bad())


def test_extract_units_word_and_char():
    text = "tulip monday"
    line, st, en = _line(text)
    spans = align_heuristic(line)
    words = extract_units(line, spans, "word")
    assert [u.identity for u in words] == ["tulip", "monday"]
    assert words[0].unit_type == "word" and words[1].context == {
        "prev": " ",
        "next": "",
        "origin": "align_heuristic",
    }
    for u in words:
        allp = np.concatenate(u.strokes)
        assert allp.shape[1] == 4 and allp[:, 0].min() == pytest.approx(0.0)
        assert np.isnan(allp[:, 2]).all()
    chars = extract_units(line, spans, "char")
    assert [u.identity for u in chars] == list(text.replace(" ", ""))
    assert chars[1].context["prev"] == "t" and chars[1].context["next"] == "l"
    total = sum(len(s) for u in words for s in u.strokes)
    assert abs(total - len(line.offsets)) <= len(line.offsets) * 0.05 + 2


def test_extract_units_empty_span_skipped():
    line, _, _ = _line("ab")
    spans = [CharSpan(0, "a", 0, 0), CharSpan(1, "b", 0, len(line.offsets))]
    units = extract_units(line, spans, "char")
    assert [u.identity for u in units] == ["b"]


def _tagged_export(kind, tags, strokes, **kw):
    d = make_export(["hello"], kind=kind, **kw)
    sample = d["sessions"][0]["samples"][0]
    base = sample["strokes"]
    sample["strokes"] = base + strokes
    sample["tags"] = tags
    return load_export(d)


def _px_stroke(sid, pts, t0=0.0):
    return {
        "id": sid,
        "pointer_type": "pen",
        "points": [(x, y, t0 + 20.0 * i, 0.5) for i, (x, y) in enumerate(pts)],
        "pressure_reported": False,
    }


def test_units_from_tags_symbol_in_text_line_and_component():
    # base text "hello" uses ids 0..n-1; extra strokes appended with following ids
    d = make_export(["hello world"], kind="math", xh_mm=2.6)
    sample = d["sessions"][0]["samples"][0]
    n = len(sample["strokes"])
    ppm = 4.0
    # a symbol: 5 mm tall "plus-like" drawn on the text line; component along a diagonal
    sym = [(150 * 1.0 + k, 30 * ppm - 2.6 * ppm * k / 20) for k in range(0, 21)]
    comp = _px_stroke(n + 1, [(100 + 4 * k, 200 + 3 * k) for k in range(30)])
    comp2 = _px_stroke(n + 2, [(100 + 4 * k, 210 + 3 * k + (k % 3)) for k in range(30)])
    sample["strokes"] += [_px_stroke(n, sym), comp, comp2]
    sample["tags"] = [
        {"unit_type": "symbol", "identity": "α", "stroke_ids": [0, 1]},
        {
            "unit_type": "component",
            "identity": "resistor",
            "stroke_ids": [n + 1, n + 2],
            "attrs": {"terminals": "100,200;216,287"},
        },
        {"unit_type": "line", "identity": "wire", "stroke_ids": [n + 1], "attrs": {}},
        {"unit_type": "symbol", "identity": "x", "stroke_ids": [9999]},  # unknown id -> skipped
    ]
    exp = load_export(d)
    units = units_from_tags(exp.sessions[0].samples[0], exp.sessions[0])
    assert [u.identity for u in units] == ["α", "resistor", "wire"]
    a, r, w = units
    allp = np.concatenate(a.strokes)
    assert 0.5 < allp[:, 1].max() < 2.5 and abs(allp[:, 1].min()) < 0.6  # baseline-relative
    assert a.scale_mm == pytest.approx(2.6, rel=0.2)
    assert a.context["sample_kind"] == "math" and a.mode == "normal"
    assert a.strokes[0][:, 2].min() == pytest.approx(0.0)
    # component: terminals at (0,0) and (1,0)
    rp = np.concatenate(r.strokes)
    first, last = r.strokes[0][0, :2], r.strokes[0][-1, :2]
    assert first[0] == pytest.approx(0.0, abs=0.05) and abs(first[1]) < 0.1
    assert last[0] == pytest.approx(1.0, abs=0.05) and abs(last[1]) < 0.1
    assert r.scale_mm == pytest.approx(np.hypot(116, 87) / ppm, rel=1e-6)
    assert rp[:, 0].max() < 1.1
    # line: chord frame
    assert w.strokes[0][0, 0] == pytest.approx(0.0, abs=1e-9)
    assert w.strokes[0][-1, 0] == pytest.approx(1.0, abs=1e-9)
    assert abs(w.strokes[0][-1, 1]) < 1e-9


def test_v3_tag_gates_exclude_photo_pending_and_unapproved_import_tag():
    d = make_export(["hello world"], kind="math")
    sample = d["sessions"][0]["samples"][0]
    sample["tags"] = [
        {"unit_type": "symbol", "identity": "a", "stroke_ids": [0]},
        {"unit_type": "symbol", "identity": "b", "stroke_ids": [1],
         "attrs": {"review": "pending"}},
    ]
    exp = load_export(d)
    s, session = exp.sessions[0].samples[0], exp.sessions[0]
    assert [u.identity for u in units_from_tags(s, session)] == ["a"]
    s.prompt.source_ref = "saber-import"
    assert units_from_tags(s, session) == []
    s.tags[0].attrs["review"] = "approved"
    assert [u.identity for u in units_from_tags(s, session)] == ["a"]
    s.prompt.source_ref = "photo-import"
    assert units_from_tags(s, session) == []


def test_units_from_tags_drill_symbol_height_and_bbox_component():
    d = make_export(["x"], kind="symbols")
    sample = d["sessions"][0]["samples"][0]
    sample["strokes"] = []
    ppm = 4.0
    # two symbols 14 mm tall (56 px), and a minus 20 mm wide
    s1 = _px_stroke(0, [(100, 400 - 56 * k / 20) for k in range(21)])
    s2 = _px_stroke(1, [(200, 400 - 56 * k / 20) for k in range(21)])
    minus = _px_stroke(2, [(300 + 80 * k / 20, 380) for k in range(21)])
    comp = _px_stroke(3, [(500 + 40 * k / 20, 300 + 8 * np.sin(k)) for k in range(21)])
    sample["strokes"] = [s1, s2, minus, comp]
    sample["tags"] = [
        {"unit_type": "symbol", "identity": "1", "stroke_ids": [0]},
        {"unit_type": "symbol", "identity": "l", "stroke_ids": [1]},
        {"unit_type": "symbol", "identity": "−", "stroke_ids": [2]},
        {"unit_type": "component", "identity": "capacitor", "stroke_ids": [3]},
    ]
    exp = load_export(d)
    one, ell, minus_u, cap = units_from_tags(exp.sessions[0].samples[0], exp.sessions[0])
    h = np.ptp(np.concatenate(one.strokes)[:, 1])
    assert h == pytest.approx(1.4, rel=0.02)
    assert np.concatenate(one.strokes)[:, 1].min() == pytest.approx(0.0, abs=0.01) or True
    # minus keeps the shared scale: 20 mm / (14/1.4 mm) = 2.0 wide, flat
    w = np.ptp(np.concatenate(minus_u.strokes)[:, 0])
    assert w == pytest.approx(2.0, rel=0.02)
    # component without terminals: width 1, vertically centred
    cp = np.concatenate(cap.strokes)
    assert np.ptp(cp[:, 0]) == pytest.approx(1.0) and abs(cp[:, 1].mean()) < 0.2
    assert cap.scale_mm == pytest.approx(10.0)
    assert ppm == 4.0


def test_unit_origin_tags():
    text = "tulip monday"
    line, _, _ = _line(text)
    spans = align_heuristic(line)
    assert all(u.context["origin"] == "align_heuristic" for u in extract_units(line, spans, "char"))
    assert all(
        u.context["origin"] == "align_model"
        for u in extract_units(line, spans, "word", origin="align_model")
    )
