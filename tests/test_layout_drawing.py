import numpy as np
import pytest

from hwclone.layout.config import LayoutConfig
from hwclone.layout.drawing import DrawingError, layout_drawing
from hwclone.layout.engine import layout_document
from hwclone.layout.parser import DrawingBlock, parse_document


def test_drawing_fence_is_parsed_and_flows_through_figure_layout():
    doc = parse_document(
        '```drawing\n{"paths":[[[0,0],[10,10],[20,0]]],"labels":[{"text":"A","x":10,"y":25}]}\n```'
    )
    assert isinstance(doc.blocks[0], DrawingBlock)
    page_model = layout_document(doc, LayoutConfig())
    units = page_model.pages[0].units
    assert {u.kind for u in units} == {"curve", "word"}
    assert all(u.group == "drawing:0" for u in units)
    path = next(u.path for u in units if u.kind == "curve")
    assert np.isfinite(path).all()


@pytest.mark.parametrize(
    "name", ["Primitives", "Free body", "State machine", "Flowchart", "Organic"]
)
def test_named_guides(name):
    units, width, height = layout_drawing(name, LayoutConfig())
    assert units and width > 0 and height > 0
    assert all(u.kind in ("line", "curve") for u in units)


@pytest.mark.parametrize(
    "src",
    [
        '{"paths":[]}',
        '{"paths":[[[0,0]]]}',
        '{"paths":[[[0,"x"],[1,2]]]}',
        '{"paths":[[[0,0],[1,1]]],"labels":[{"text":"A","x":0}]}',
        "not a guide",
    ],
)
def test_invalid_drawing_data_raises_clean_error(src):
    with pytest.raises(DrawingError):
        layout_drawing(src, LayoutConfig())
