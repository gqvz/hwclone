import re
import xml.etree.ElementTree as ET

import numpy as np
import pytest

from hwclone.render import common, render_pdf, render_svg
from hwclone.types import InkDocument, InkPage, PenStroke, Ruling


def make_doc(n_pages=2, pressure=True):
    t = np.linspace(0, 1, 30)
    pts = np.column_stack([20 + 100 * t, 50 + 5 * np.sin(8 * t)])
    pages = []
    for i in range(n_pages):
        strokes = [
            PenStroke(
                pts + [0, 10 * i],
                pressure=(0.2 + 0.7 * t) if pressure else None,
                speed=np.full(30, 30.0),
            ),
            PenStroke(np.array([[30.0, 100.0], [31.0, 100.5]]), pressure=np.array([0.5, 0.5])),
            PenStroke(np.array([[40.0, 120.0]])),  # a dot
        ]
        pages.append(InkPage(210.0, 297.0, strokes, Ruling()))
    return InkDocument(pages)


@pytest.mark.parametrize("paper", ["ruled", "plain", "grid"])
def test_pdf_created(tmp_path, paper):
    out = tmp_path / "a.pdf"
    render_pdf(make_doc(3), out, paper=paper)
    data = out.read_bytes()
    assert data.startswith(b"%PDF")
    assert len(re.findall(rb"/Type\s*/Page\b(?!s)", data)) == 3
    assert b"%%EOF" in data[-32:]


def test_pdf_pressure_width_changes_size(tmp_path):
    a, b = tmp_path / "a.pdf", tmp_path / "b.pdf"
    render_pdf(make_doc(1), a, pressure_to_width=True)
    render_pdf(make_doc(1), b, pressure_to_width=False)
    assert a.stat().st_size != b.stat().st_size


def test_pdf_page_size(tmp_path):
    out = tmp_path / "a.pdf"
    render_pdf(make_doc(1), out)
    m = re.search(rb"/MediaBox\s*\[\s*0\s+0\s+([\d.]+)\s+([\d.]+)\s*\]", out.read_bytes())
    assert m and float(m.group(1)) == pytest.approx(210 * 72 / 25.4, abs=0.1)
    assert float(m.group(2)) == pytest.approx(297 * 72 / 25.4, abs=0.1)


def test_pdf_rejects_bad_input(tmp_path):
    with pytest.raises(ValueError):
        render_pdf(make_doc(1), tmp_path / "x.pdf", paper="lined")
    with pytest.raises(ValueError):
        render_pdf(InkDocument([]), tmp_path / "x.pdf")


def test_svg_parses_and_has_polylines(tmp_path):
    out = tmp_path / "a.svg"
    s = render_svg(make_doc(2), out, page=1)
    assert out.read_text() == s
    root = ET.fromstring(s)
    ns = "{http://www.w3.org/2000/svg}"
    assert root.get("viewBox") == "0 0 210 297"
    polys = list(root.iter(ns + "polyline"))
    assert len(polys) >= 3
    widths = {float(p.get("stroke-width")) for p in polys}
    assert len(widths) > 1  # pressure -> several widths
    assert list(root.iter(ns + "rect"))


def test_svg_papers_and_no_pressure():
    d = make_doc(1, pressure=False)
    ruled = render_svg(d, paper="ruled")
    plain = render_svg(d, paper="plain")
    grid = render_svg(d, paper="grid")
    assert ruled.count("<line") > plain.count("<line") == 0
    assert grid.count("<line") > ruled.count("<line")
    ET.fromstring(grid)
    root = ET.fromstring(render_svg(d, pen_width_mm=0.6, paper="plain"))
    ns = "{http://www.w3.org/2000/svg}"
    assert {p.get("stroke-width") for p in root.iter(ns + "polyline")} == {"0.600"}


def test_stroke_runs_merging():
    t = np.linspace(0, 1, 101)
    s = PenStroke(np.column_stack([t * 50, np.zeros(101)]), pressure=t)
    runs = common.stroke_runs(s, 0.45)
    assert 1 < len(runs) < 40  # merged, not one per segment
    assert sum(len(r[0]) - 1 for r in runs) == 100  # all segments covered, endpoints shared
    for (a, _), (b, _) in zip(runs, runs[1:], strict=False):
        assert np.allclose(a[-1], b[0])
    ws = [w for _, w in runs]
    assert ws == sorted(ws)
    assert ws[0] >= 0.45 * 0.6 - 0.02 and ws[-1] <= 0.45 * 1.4 + 0.02
    assert len(common.stroke_runs(s, 0.45, pressure_to_width=False)) == 1
    assert common.stroke_runs(PenStroke(np.zeros((0, 2))), 0.45) == []
