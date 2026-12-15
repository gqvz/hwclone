import json

import numpy as np
import pytest

from hwclone.align.regions import annotate_row, diagram_like
from hwclone.model.bank import balance_words
from hwclone.model.symbol_context import ContextModel, apply_context, examples, features
from hwclone.saber import import_saber, verify_words
from hwclone.schema import Tag
from hwclone.types import UnitSample


def recording(tmp_path, paths):
    path = tmp_path / "test.sbn"
    path.write_text(json.dumps({"z": [{"s": [{"p": p.tolist()} for p in paths]}]}))
    return import_saber(path, lambda _: "", page_text={})[0]


def pending(word, ids):
    return Tag(
        identity=word,
        stroke_ids=ids,
        unit_type="word",
        attrs={"review": "pending", "recognizer": "trocr", "row": "0", "region": "math"},
    )


def test_symbol_model_keeps_sin_zero_and_recognizes_crossed_oval(tmp_path):
    angle = np.linspace(0, 2 * np.pi, 35)
    zero = np.column_stack([5 * np.cos(angle), 9 * np.sin(angle)])
    bar = np.array([[-5, 0], [5, 0]])
    other = np.array([[0, 0], [4, 9]])
    rows = []
    for scale in [0.9, 1, 1.2]:
        for shapes, label in [([zero], "0"), ([zero, bar], "θ"), ([other], "?")]:
            paths = {i: p * scale for i, p in enumerate(shapes)}
            rows.append((features(paths, list(paths)), label))
    model = ContextModel.fit(rows, "me", device="cpu")
    path = tmp_path / "model.npz"
    model.save(path)
    with pytest.raises(ValueError, match="writer"):
        ContextModel.load(path, "other")
    model = ContextModel.load(path, "me")
    export = recording(tmp_path, [zero, bar, zero + [100, 0], other - [60, 0]])
    s = export.sessions[0].samples[0]
    s.tags = [pending("sin", [3]), pending("0", [0, 1]), pending("0", [2])]
    assert apply_context(export, model) == 1
    assert [t.identity for t in s.tags] == ["sin", "θ", "0"]
    assert s.tags[1].attrs["ocr_identity"] == "0"
    assert s.tags[1].attrs["review"] == "pending"
    assert apply_context(export, model) == 0
    assert not list(examples([export], "me"))
    s.tags[1].attrs["review"] = "approved"
    assert len(list(examples([export, export], "me"))) == 1
    assert not list(examples([export], "someone"))
    s.prompt.source_ref = "photo-import"
    assert not list(examples([export], "me"))


def test_dual_requires_independent_match_before_changing_group(tmp_path):
    paths = [
        np.array([[0, 0], [3, 10]]),
        np.array([[4, 0], [7, 10]]),
        np.array([[11, 9], [12, 11]]),
    ]
    export = recording(tmp_path, paths)
    sample = export.sessions[0].samples[0]
    tag = pending("ink", [0, 1, 2])
    tag.attrs["region"] = "prose"
    sample.tags = [tag]

    class Small:
        batch_size = 1
        checkpoint = "small"

        def scored_batch(self, images):
            assert len(images) == 4
            return [("in", 0.8)] * 2 + [("ink", 0.95)] * 2

    class Large:
        checkpoint = "large"
        text = "Ink"

        def scored_batch(self, images):
            assert len(images) == 1
            return [(self.text, 0.9)]

    second = Large()
    assert not verify_words(export, Small(), second)
    assert tag.stroke_ids == [0, 1, 2]
    second.text = "ink"
    assert verify_words(export, Small(), second) == 1
    assert tag.stroke_ids == [0, 1]
    assert len(sample.strokes) == 3 and not sample.reviewed
    assert tag.attrs["second_checkpoint"] == "large"
    assert not verify_words(export, Small(), second)


def test_geometry_distinguishes_frame_and_fraction():
    sm = np.array([[0, 0], [2, 3]])
    assert diagram_like([sm] * 6 + [sm * 20])
    paths = {1: sm, 2: np.array([[-5, 5], [12, 5]]), 3: sm + [1, 8]}
    tags = [pending(t, [i]) for i, t in enumerate(["1", "−", "2"], 1)]
    assert annotate_row(tags, paths, 1) == "math"
    assert [t.attrs["position"] for t in tags] == ["numerator", "fraction-bar", "denominator"]
    merged = pending("relish", [1, 2, 3])
    annotate_row([merged], paths, 1)
    assert merged.attrs["region"] == "math"
    assert merged.attrs["numerator_strokes"] == "1"
    assert merged.attrs["denominator_strokes"] == "3"
    assert merged.attrs["bar_stroke"] == "2"
    assert merged.attrs["review"] == "pending"


def test_repeated_auto_words_do_not_crowd_out_rare_or_manual_ink():
    auto = [
        UnitSample("the", "word", [], {"auto_verifier": "v", "tight_score": str(i / 10)})
        for i in range(10)
    ]
    manual = UnitSample("the", "word", [])
    rare = UnitSample("work", "word", [], {"auto_verifier": "v"})
    assert balance_words([manual, *auto, rare]) == [manual, *auto[2:], rare]
