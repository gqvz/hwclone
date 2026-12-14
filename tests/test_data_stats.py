import json

import numpy as np
import pytest

from hwclone.data import compute_style_stats, contexts_for_text, coverage_report
from hwclone.data._synthetic import make_export
from hwclone.data.coverage import derive_targets
from hwclone.schema import load_export
from hwclone.types import StyleStats


def test_stats_empty_defaults():
    assert compute_style_stats([]) == StyleStats()


def test_stats_recover_known_values():
    texts = ["good morning sunny day again", "many words in a long line", "pen paper ink and desk"]
    exp = load_export(
        make_export(texts, xh_mm=2.6, slant_deg=10.0, speed_mm_s=30.0, line_spacing_mm=9.0)
    )
    st = compute_style_stats([exp])
    assert st.n_samples == 1
    assert abs(st.pen_speed_mm_s - 30.0) / 30.0 < 0.15
    assert abs(st.x_height_mm - 2.6) / 2.6 < 0.15
    assert abs(np.rad2deg(st.slant_rad_mean) - 10.0) < 3.0
    assert abs(st.line_spacing_mm - 9.0) < 1.5
    assert abs(st.word_gap_mm - 2.2 * 2.6) < 1.0  # make_export puts 2.2 x-heights between words
    assert not st.has_pressure
    assert 0.03 < st.pen_lift_s < 0.3
    assert set(st.per_mode) == {"normal"}
    assert abs(st.per_mode["normal"]["pen_speed_mm_s"] - st.pen_speed_mm_s) < 1e-9


def test_stats_exclude_photo_and_unreviewed_imports():
    photo = make_export()
    photo["sessions"][0]["samples"][0]["prompt"]["source_ref"] = "photo-import"
    saber = make_export()
    saber["sessions"][0]["samples"][0]["prompt"]["source_ref"] = "saber-import"
    desktop = make_export()
    desktop["sessions"][0]["samples"][0]["prompt"]["source_ref"] = "desktop-capture"
    assert compute_style_stats([load_export(photo)]).n_samples == 0
    assert compute_style_stats([load_export(saber)]).n_samples == 0
    assert compute_style_stats([load_export(desktop)]).n_samples == 0
    reviewed = load_export(saber)
    reviewed.sessions[0].samples[0].reviewed = True
    assert compute_style_stats([reviewed]).n_samples == 1


def test_coverage_v3_source_and_tag_gates(tmp_path):
    photo = make_export(["hello world"])
    photo["sessions"][0]["samples"][0]["prompt"]["source_ref"] = "photo-import"
    assert coverage_report([load_export(photo)], tmp_path / "missing-targets.json").n_samples == 0

    saber = make_export(["hello world"], kind="symbols")
    sample = saber["sessions"][0]["samples"][0]
    sample["prompt"]["source_ref"] = "saber-import"
    sample["tags"] = [
        {"unit_type": "symbol", "identity": "a", "stroke_ids": [0],
         "attrs": {"review": "approved"}},
        {"unit_type": "symbol", "identity": "b", "stroke_ids": [1],
         "attrs": {"review": "pending"}},
        {"unit_type": "symbol", "identity": "c", "stroke_ids": [2]},
    ]
    report = coverage_report([load_export(saber)], tmp_path / "missing-targets.json")
    assert report.context_counts == {}
    assert report.symbol_counts == {"a": 1}


def test_stats_per_mode_overrides():
    fast = load_export(make_export(speed_mm_s=60.0, mode="rushed"))
    slow = load_export(make_export(speed_mm_s=20.0, mode="neat"))
    st = compute_style_stats([fast, slow])
    assert st.n_samples == 2
    assert st.per_mode["rushed"]["pen_speed_mm_s"] > 2.0 * st.per_mode["neat"]["pen_speed_mm_s"]
    assert abs(st.per_mode["rushed"]["pen_speed_mm_s"] - 60) / 60 < 0.15


def test_stats_pressure():
    d = make_export()
    for s in d["sessions"][0]["samples"][0]["strokes"]:
        s["pressure_reported"] = True
        s["points"] = [(x, y, t, 0.3 + 0.4 * (i % 2)) for i, (x, y, t, _) in enumerate(s["points"])]
    st = compute_style_stats([load_export(d)])
    assert st.has_pressure and 0.4 < st.pressure_mean < 0.6 and st.pressure_std > 0.1


def test_contexts_for_text():
    assert contexts_for_text("Hi a-b") == ["^h", "hi", "i$", "^a", "a$", "^b", "b$"]
    assert contexts_for_text("it's") == ["^i", "it", "t$", "^s", "s$"]
    assert contexts_for_text("123") == []


def test_derive_targets():
    t = derive_targets(["the cat the cat the dog"], 3)
    assert "th" in t and "he" in t and "^t" in t and "^c" in t and "^d" in t
    assert "ca" not in t  # only 2 occurrences, not a start/end context
    assert "do" not in t


def test_coverage_with_targets_file(tmp_path):
    targets = tmp_path / "t.json"
    targets.write_text(
        json.dumps({"version": 1, "repeat_target": 2, "contexts": ["^h", "he", "el", "zz"]})
    )
    d = make_export(["hello hello", "he"])
    exp = load_export(d)
    rep = coverage_report([exp], targets)
    # prose text counted from the prompt: "hello hello he"
    assert rep.context_counts["^h"] == 3 and rep.context_counts["he"] == 3
    assert rep.context_counts["el"] == 2
    assert rep.context_targets == dict.fromkeys(["^h", "he", "el", "zz"], 2)
    assert rep.context_fraction() == pytest.approx(6 / 8)
    assert rep.missing_contexts() == [("zz", 2)]
    txt = rep.to_text()
    assert "contexts" in txt and "zz(2)" in txt
    assert rep.to_dict()["contexts"]["covered"] == 3


def test_coverage_tags_and_corpus(tmp_path, monkeypatch):
    monkeypatch.setenv("HWCLONE_SHARED", str(tmp_path))
    (tmp_path / "vocab.json").write_text(
        json.dumps({"symbols": [{"id": "α"}, {"id": "+"}], "components": [{"id": "resistor"}]})
    )
    d = make_export(["abab"], kind="symbols")
    sample = d["sessions"][0]["samples"][0]
    sample["tags"] = [
        {"unit_type": "symbol", "identity": "α", "stroke_ids": [0]},
        {"unit_type": "symbol", "identity": "α", "stroke_ids": [1]},
        {"unit_type": "component", "identity": "resistor", "stroke_ids": [2]},
    ]
    rep = coverage_report([load_export(d)], corpus=["abab abab abab ab"])
    assert rep.symbol_counts == {"α": 2}
    assert rep.symbol_targets == {"α": 3, "+": 3}
    assert rep.component_targets == {"resistor": 5} and rep.component_counts == {"resistor": 1}
    assert rep.symbol_fraction() == pytest.approx(2 / 6)
    assert "ab" in rep.context_targets and "^a" in rep.context_targets
    assert rep.context_counts == {}  # symbols samples don't count prose contexts
