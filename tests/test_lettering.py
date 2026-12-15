import numpy as np
import pytest

from hwclone.align.tags import units_from_tags
from hwclone.data._synthetic import make_export
from hwclone.data.offsets import strokes_to_offsets
from hwclone.data.style_distance import compare_style
from hwclone.model.bank import UnitBank, learn_rhythm
from hwclone.model.direct import generate_lines
from hwclone.model.line_decoder import LineDecoder
from hwclone.realize import RealizeConfig, Resources, realize
from hwclone.schema import Tag, load_export
from hwclone.types import Box, LineSample, Page, PageModel, PenStroke, Unit, UnitSample


def test_clusters_do_not_bridge_unapproved_letters_or_word_gaps():
    data = make_export()
    sample = data["sessions"][0]["samples"][0]
    sample["strokes"] = [
        dict(
            id=i,
            pointer_type="pen",
            points=[[x, 15, 0, 0.4], [x + 4, 25, 5, 0.5], [x + 7, 16, 10, 0.5]],
        )
        for i, x in enumerate([10, 20, 30, 40, 80])
    ]
    session = load_export(data).sessions[0]
    s = session.samples[0]
    s.tags = [
        Tag(
            identity=c,
            stroke_ids=[i],
            unit_type="char",
            attrs={"review": "pending" if i == 2 else "approved"},
        )
        for i, c in enumerate("abcde")
    ]
    units = units_from_tags(s, session, clusters=True)
    assert [u.identity for u in units if u.unit_type == "cluster"] == ["ab"]
    assert units[1].context["prev"] == "a"
    assert units[2].context["next"] == "$"
    assert units[3].context["prev"] == "^"


def test_context_selection_and_continuous_joins_survive_reload(tmp_path):
    bank = UnitBank(augment=False, lettering="rhythm")
    p = np.array([[0.0, 0.0], [0.5, 1.0], [1.0, 0.0]])
    for prev, n in [("a", 1), ("b", 2)]:
        bank.add(UnitSample("c", "char", [p] * n, context={"prev": prev, "origin": "tag"}))
    joined = UnitSample("ab", "word", [p], context={"origin": "tag"})
    learn_rhythm(bank, [joined], None)
    bank = UnitBank.load(bank.save(tmp_path / "bank"))
    assert len(bank.sample("c", "char", context={"prev": "b"}, rng=np.random.default_rng(3))) == 2
    resources = Resources.default()
    resources.units = bank
    u = Unit("word", "word", "abc", Box(20, 20, 30, 10), baseline_y=25)
    ink = realize(PageModel([Page(210, 297, [u])]), resources, RealizeConfig(realism=False))
    assert ink.meta["clusters"] == 1 and not ink.meta["missing_letters"]
    assert len(ink.pages[0].strokes) == 3


def test_decoder_keeps_lifts_endpoints_and_non_text(tmp_path):
    path = tmp_path / "line.pt"
    with pytest.raises(ValueError, match="Verify"):
        LineDecoder.fit([], 3, path)
    x = np.linspace(0, 6, 40)
    p = np.stack([x, np.sin(x)], axis=1)
    LineDecoder.fit([LineSample("ab", strokes_to_offsets([p]))], 3, path)
    decoder = LineDecoder.load(path)
    units = [Unit("a", "word", "ab", Box(0, 0, 10, 5), group="text:0")]
    strokes = [PenStroke(p.copy(), unit_id=i) for i in ["a", "a", "drawing"]]
    assert decoder.decode(units, strokes, 3) == 1
    for s in strokes[:2]:
        np.testing.assert_array_equal(s.points[[0, -1]], p[[0, -1]])
        assert np.isfinite(s.points).all()
    np.testing.assert_array_equal(strokes[-1].points, p)


def test_direct_sampling_preserves_line_boundaries_and_pen_lifts():
    class Model:
        calls = []

        def sample(self, text, **kwargs):
            self.calls.append(text)
            return np.array([[0, 0, 0], [1, 1, 1], [2, 3, 1]]), None

    model = Model()
    doc = generate_lines(model, ["two words"] + [""] * 18 + ["another line"])
    assert model.calls == ["two words", "another line"]
    assert [len(p.strokes) for p in doc.pages] == [2, 2]


def test_style_distinguishes_pen_direction_without_ocr():
    s = np.array([[0.0, 0.0], [2.0, 1.0], [3.0, 3.0]])
    assert max(compare_style([["x", [s], [s * 3 + 10]]]).values()) < 1e-8
    assert compare_style([["x", [s], [s[::-1]]]])["direction_tv"] > 0.9
