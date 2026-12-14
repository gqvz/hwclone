import numpy as np

from hwclone.align.geometry import reference, suggest_geometry
from hwclone.schema import Stroke


def _stroke(sid, points):
    return Stroke(
        id=sid,
        pointer_type="pen",
        points=[(float(x), float(y), float(i), 0.5) for i, (x, y) in enumerate(points)],
    )


def test_references_have_expected_names_and_polylines():
    for name in ("Free body", "State machine", "Flowchart", "Organic", "Primitives"):
        elements = reference(name)
        assert elements
        assert all(set(e) == {"kind", "identity", "paths"} for e in elements)
        assert all(e["kind"] in {"line", "curve", "label"} for e in elements)
        assert all(len(p) >= 2 for e in elements for p in e["paths"])
        assert all(len(pt) == 2 for e in elements for p in e["paths"] for pt in p)


def test_unknown_reference_errors():
    try:
        reference("unknown")
    except ValueError:
        pass
    else:
        raise AssertionError("unknown reference should fail")


def test_custom_reference_with_arbitrary_vectors():
    ref = '{"paths":[[[0,0],[10,0]],[[0,10],[5,20],[10,10]]]}'
    line = _stroke(7, [(200, 20), (300, 20)])
    tags = suggest_geometry([line], ref)
    assert [(t.identity, t.stroke_ids) for t in tags] == [("path-1", [7])]
    retrace = _stroke(8, [(200, 20), (300, 22)])
    assert [t.stroke_ids for t in suggest_geometry([retrace, line], ref)] == [[7]]


def test_matching_is_translation_scale_and_direction_invariant():
    template = reference("Primitives")[0]["paths"][0]
    points = np.asarray(template)
    # Uniformly scale and translate; reverse the drawing direction.
    transformed = points[::-1] * 1.7 + [123, -47]
    tags = suggest_geometry([_stroke(91, transformed)], "Primitives")
    assert len(tags) == 1
    tag = tags[0]
    assert tag.stroke_ids == [91]
    assert tag.identity == "horizontal"
    assert tag.attrs["recognizer"] == "geometry"
    assert tag.attrs["review"] == "pending"
    assert tag.attrs["reference"] == "Primitives"


def test_unmatched_and_ambiguous_ink_abstains():
    stray = _stroke(4, [(0, 0), (10, 60), (20, 0)])
    assert suggest_geometry([stray], "Primitives") == []


def test_same_shape_different_position():
    guide = "State machine"
    paths = [e["paths"][0] for e in reference(guide)]
    strokes = [_stroke(10 + i, np.asarray(p)[::-1] * 2 + 48) for i, p in enumerate(paths)]
    tags = suggest_geometry(strokes[::-1], guide)
    assert {t.identity: t.stroke_ids for t in tags if t.identity.startswith("state-")} == {
        "state-A": [10],
        "state-B": [11],
    }
