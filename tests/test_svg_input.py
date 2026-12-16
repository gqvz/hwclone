import numpy as np
import pytest

from hwclone.layout.drawing import DrawingError
from hwclone.layout.engine import layout_document
from hwclone.layout.parser import parse_document


def test_svg_preserves_pen_lifts_transform_and_labels():
    source = """```svg
    <svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 200 100">
      <path d="M0 0 H100 M0 10 Q50 50 100 10"/>
      <g transform="translate(50 0)">
        <circle cx="0" cy="30" r="5"/>
        <text x="0" y="50" text-anchor="middle">peak</text>
      </g>
    </svg>
    ```"""
    page = layout_document(parse_document(source)).pages[0]
    line, curve, circle, label = page.units
    assert line.kind == "line" and curve.kind == circle.kind == "curve"
    assert label.kind == "word" and label.identity == "peak"
    assert curve.path[:, 1].max() > curve.path[0, 1] > line.path[-1, 1]
    np.testing.assert_allclose(circle.path[0], circle.path[-1])
    assert label.box.x + label.box.w / 2 == pytest.approx(line.path[:, 0].mean())


@pytest.mark.parametrize("body", ["<script/>", "<image href='photo'/>", "<use/>", "<g/>"])
def test_reject_unsupported_svg(body):
    with pytest.raises(DrawingError):
        layout_document(parse_document(f"```svg\n<svg>{body}</svg>\n```"))
