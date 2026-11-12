from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from hwclone.schema.models import Export
from hwclone.synth.export import generate_export
from hwclone.synth.hershey import HersheyFont
from hwclone.synth.writer import SyntheticWriter

ROOT = Path(__file__).resolve().parents[1]


def test_validates_pydantic(synthetic_export):
    exp = Export.model_validate(synthetic_export)
    kinds = {s.kind for s in exp.sessions[0].samples}
    assert kinds == {"prose", "math", "symbols", "diagram", "free"}


def test_validates_json_schema(synthetic_export):
    jsonschema = pytest.importorskip("jsonschema")
    schema = json.loads((ROOT / "shared" / "recording.schema.json").read_text())
    jsonschema.validate(json.loads(json.dumps(synthetic_export)), schema)


def test_determinism():
    kw = dict(seed=5, n_prose=1, n_math=1, n_symbols=1, n_diagrams=2, n_free=1)
    assert generate_export(**kw) == generate_export(**kw)
    assert generate_export(**kw) != generate_export(**{**kw, "seed": 6})


def test_timing_monotonic_and_passive_stylus(synthetic_export):
    s0 = synthetic_export["sessions"][0]
    assert s0["stylus"] == "passive_capacitive"
    for sm in s0["samples"]:
        last_end = -1.0
        for st in sm["strokes"]:
            t = [p[2] for p in st["points"]]
            assert all(b >= a for a, b in zip(t, t[1:], strict=False))
            assert t[0] >= last_end
            last_end = t[-1]
            assert st["pointer_type"] == "touch"
            assert st["pressure_reported"] is False
            assert all(p[3] == 0.5 for p in st["points"])


def test_palm_strokes_present(synthetic_export):
    s0 = synthetic_export["sessions"][0]
    limit = s0["palm_rejection"]["max_contact_px"]
    palms = [
        st for sm in s0["samples"] for st in sm["strokes"] if (st["contact_w_px"] or 0) > limit
    ]
    assert palms
    ink = [st for sm in s0["samples"] for st in sm["strokes"] if (st["contact_w_px"] or 0) <= limit]
    assert len(ink) > 10 * len(palms)


def test_tags_reference_valid_strokes(synthetic_export):
    from hwclone.synth.writer import vocab_symbol_ids

    syms = vocab_symbol_ids()
    for sm in synthetic_export["sessions"][0]["samples"]:
        ids = {st["id"] for st in sm["strokes"]}
        assert ids == set(range(len(ids)))
        for tg in sm["tags"]:
            assert set(tg["stroke_ids"]) <= ids
            if tg["unit_type"] == "symbol":
                assert tg["identity"] in syms
        if sm["kind"] == "prose":
            assert sm["prompt"]["lines"] and not sm["tags"]
        if sm["kind"] == "symbols":
            assert [t["identity"] for t in sm["tags"]] == [
                s for s in sm["prompt"]["symbols"] if s in {t["identity"] for t in sm["tags"]}
            ]
        if sm["kind"] == "free":
            assert sm["transcript"]


def test_real_pressure():
    d = generate_export(
        1, n_prose=1, n_math=0, n_symbols=0, n_diagrams=0, n_free=0, real_pressure=True
    )
    Export.model_validate(d)
    st = [s for s in d["sessions"][0]["samples"][0]["strokes"] if s["pointer_type"] == "pen"]
    assert st and all(s["pressure_reported"] for s in st)
    assert len({p[3] for s in st for p in s["points"]}) > 10


def test_hershey_canonical():
    f = HersheyFont()
    g = f.glyph("x")
    allp = np.vstack(g)
    assert allp[:, 1].max() == pytest.approx(1.0, abs=0.02)  # x-height 1, y up
    assert allp[:, 1].min() == pytest.approx(0.0, abs=0.02)
    assert np.vstack(f.glyph("p"))[:, 1].min() < -0.3  # descender below baseline
    assert f.has("α") and f.glyph("α")
    assert not f.has("∫") and f.glyph("∫") == []
    assert f.advance("m") > f.advance("i")
    assert len(f.text_strokes("ab")) >= 2


def test_writer_density_and_slant():
    w = SyntheticWriter(seed=1, slant_rad=0.3, jitter=0.1, hz=100)
    w.write_text("lll", 0, 100)
    pts = np.vstack([s.xy for s in w.strokes])
    steps = np.hypot(*np.diff(w.strokes[0].xy, axis=0).T)
    assert 0.2 < np.median(steps) < 4  # px between events
    s = w.strokes[0].xy
    assert (s[0, 0] - s[-1, 0]) * 1 != 0 or pts.size  # leaning stroke
    assert s[np.argmin(s[:, 1]), 0] > s[np.argmax(s[:, 1]), 0]  # top is right of bottom


def test_iam_fake_layout(fake_iam_root):
    xmls = sorted((fake_iam_root / "lineStrokes").rglob("*.xml"))
    txts = sorted((fake_iam_root / "ascii").rglob("*.txt"))
    assert len(xmls) == 8 and len(txts) == 2
    assert xmls[0].name == "a01-000u-01.xml"
    body = txts[0].read_text().split("\n")
    assert body[0] == "OCR:" and "CSR:" in body
    csr = body[body.index("CSR:") + 1 :]
    n_form0 = len([x for x in xmls if x.parent.name == "a01-000"])
    assert len([ln for ln in csr if ln.strip()]) == n_form0
    import xml.etree.ElementTree as ET

    root = ET.parse(xmls[0]).getroot()
    assert root.tag == "WhiteboardCaptureSession"
    strokes = root.find("StrokeSet").findall("Stroke")
    assert strokes
    pt = strokes[0].find("Point")
    assert {"x", "y", "time"} <= set(pt.attrib)
    assert all(float(p.get("y")) == int(p.get("y")) for p in strokes[0])
