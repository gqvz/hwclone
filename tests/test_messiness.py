import numpy as np
import pytest

from hwclone.realize.messiness import Messiness, roughen_line
from hwclone.types import PenStroke


def test_text_directed_marks_replace_automatic_choices():
    from hwclone.layout.engine import layout_document
    from hwclone.layout.parser import parse_document
    from hwclone.realize.realize import RealizeConfig, Resources, realize

    source = "the {{insert:small}} house {{fix:form|from}} {{strike:very}} {{scribble:old}} town."
    model = layout_document(parse_document(source))
    units = model.pages[0].units
    assert [u.identity for u in units] == [
        "the",
        "small",
        "house",
        "form",
        "from",
        "very",
        "old",
        "town.",
    ]
    assert units[3].group == units[4].group
    for strength in (0, 3):
        cfg = RealizeConfig(messiness=Messiness(corrections=strength))
        ink = realize(model, Resources.default(), cfg)
        assert ink.meta["edits"] == dict(insert=1, fix=1, strike=1, scribble=1)
        assert ink.meta["false_starts"] == 0
        strokes = ink.pages[0].strokes
        words = [[s.points for s in strokes if s.unit_id == u.id] for u in units]
        gap = np.vstack(words[2])[:, 0].min() - np.vstack(words[0])[:, 0].max()
        assert gap < np.ptp(np.vstack(words[1][1:])[:, 0])


def line(levels, seed, progress=1.0):
    words = []
    for i in range(12):
        strokes = []
        for j in range(3):
            pts = np.array([[0, 0], [0.7, -2.5], [1, -2.2], [2, 0]], float)
            pts += [15 + i * 11 + j * 2.6, 30]
            strokes.append(PenStroke(pts, np.full(4, 0.55), np.full(4, 30.0), str(i)))
        words.append(strokes)
    counts = {}
    roughen_line(words, 30, 2.5, 9, progress, levels, np.random.default_rng(seed), counts)
    return words, counts


def test_edit_variety_preserves_line_and_word_order():
    seen = set()
    for seed in range(180):
        words, counts = line(Messiness(3, 2, 0, 3), seed)
        seen.update(counts)
        right = 0
        for i, strokes in enumerate(words):
            if "caret" in counts and len(strokes) == 4:
                inserted = np.vstack([s.points for s in strokes[1:]])
                following = min(s.points[:, 0].min() for s in words[i + 1])
                assert following - right < np.ptp(inserted[:, 0])
                assert inserted[:, 1].max() < strokes[0].points[:, 1].min()
                strokes = strokes[:1]
            xy = np.vstack([s.points for s in strokes])
            assert xy[:, 0].min() > right
            right = xy[:, 0].max()
            assert xy[:, 1].min() >= 30 - 0.68 * 9 - 1e-6
            assert xy[:, 1].max() <= 30 + 0.28 * 9
            for s in strokes:
                assert s.unit_id == str(i)
                assert len(s.pressure) == len(s.speed) == len(s.points)
                assert np.all((s.pressure >= 0) & (s.pressure <= 1))
    assert {"caret", "strike_above", "strike_after"} <= seen
    assert {"zigzag", "loops", "fill", "ovals"} <= {name.split("_")[0] for name in seen}


def test_speed_joins_later_words_and_ink_only_changes_pressure():
    levels = Messiness(speed=3)
    early, first = line(levels, 5, 0)
    late, last = line(levels, 5)
    varied, _ = line(Messiness(speed=3, ink=3), 5)
    assert first["joins"] < last["joins"]
    assert late[0][0].speed.mean() > early[0][0].speed.mean()
    for plain, ink in zip(late, varied, strict=True):
        assert len(plain) == len(ink) == 1
        np.testing.assert_array_equal(plain[0].points, ink[0].points)
        assert np.ptp(ink[0].pressure) > 0
        assert len(ink[0].points) == len(ink[0].pressure) == len(ink[0].speed)
    with pytest.raises(ValueError):
        Messiness(ink=4)
