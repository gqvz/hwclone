import struct
from zipfile import ZipFile

import pytest

from hwclone.saber import _read_stroke, _tag_words, import_saber
from hwclone.schema import Stroke, dump_export, load_export

bson = pytest.importorskip("bson", reason="install the saber extra to test the importer")


@pytest.mark.parametrize(("symbol", "paths"), [
    ("=", [[(0, 0), (10, 0)], [(0, 4), (10, 4)]]),
    ("+", [[(0, 5), (10, 5)], [(5, 0), (5, 10)]]),
    ("≤", [[(10, 0), (0, 5), (10, 10)], [(0, 14), (10, 14)]]),
])
def test_isolated_operator_keeps_each_bar(symbol, paths):
    ink = [
        Stroke(id=i, points=[(x, y, 0, 0.5) for x, y in path],
               pointer_type="pen", pressure_reported=False)
        for i, path in zip([2, 7], paths, strict=True)
    ]
    for prompt in (symbol, [symbol]):
        tags, skipped = _tag_words(ink, lambda _: pytest.fail("OCR"), text=prompt)
        assert skipped == 0
        assert [(t.identity, t.stroke_ids) for t in tags] == [(symbol, [2, 7])]


def _stroke(x, y):
    return {
        "ty": "fountainPen",
        "pe": True,
        "p": [struct.pack("<fff", x + i, y + i % 3, 0.25 + i * 0.125) for i in range(5)],
    }


def test_ocr_parallel_bars_correct_only_the_pending_suggestion(monkeypatch):
    import numpy as np

    from hwclone.saber import _equals_bars

    monkeypatch.setattr("hwclone.saber.split_lines", lambda paths: [paths])
    bars = [np.array([[0, y], [10, y + 2], [20, y]]) for y in (0, 6)]
    assert _equals_bars(bars, [0, 1])
    assert not _equals_bars([*bars, np.array([[0, -3], [20, 9]])], [0, 1])
    ink = [
        Stroke(id=i, points=[(x, y, 0, 0.5) for x, y in path],
               pointer_type="pen", pressure_reported=False)
        for i, path in enumerate(bars)
    ]
    tags, _ = _tag_words(ink, lambda _: "#")
    assert [(t.identity, t.attrs["review"]) for t in tags] == [("=", "pending")]
    assert tags[0].attrs["ocr_identity"] == "#"
    assert _tag_words(ink, lambda _: "", text="#")[0][0].identity == "#"


def test_saber_keeps_stroke_ids_coordinates_and_pressure(tmp_path):
    archive_path = tmp_path / "sample.sba"
    note = {
        "v": 19,
        "z": [
            {"w": 900, "h": 1250, "s": [_stroke(12, 20), _stroke(20, 20), _stroke(65, 20)]},
            {"w": 900, "h": 1250, "s": [_stroke(12, 20)]},
        ],
    }
    with ZipFile(archive_path, "w") as archive:
        archive.writestr("main.sbn2", bson.BSON.encode(note))

    export, skipped = import_saber(archive_path, lambda image: "Hello world", page_width_mm=180)
    assert skipped == 1
    sample = export.sessions[0].samples[0]
    assert [(tag.identity, tag.stroke_ids) for tag in sample.tags] == [
        ("Hello", [0, 1]),
        ("world", [2]),
    ]
    assert sample.strokes[0].points[0] == (12, 20, 0, 0.25)
    assert sample.strokes[0].pressure_reported
    assert export.sessions[0].device.px_per_mm == 5
    assert not export.sessions[1].samples[0].tags
    assert len(export.sessions[1].samples[0].strokes) == 1

    output = tmp_path / "tags.json"
    dump_export(export, output)
    assert load_export(output) == export


def test_saber_uses_supplied_prompt_and_skips_ocr(tmp_path):
    archive_path = tmp_path / "given.sba"
    strokes = [_stroke(12, 20), _stroke(20, 20), _stroke(65, 20)]
    note = {"v": 19, "z": [{"w": 900, "h": 1250, "s": strokes}]}
    with ZipFile(archive_path, "w") as archive:
        archive.writestr("main.sbn2", bson.BSON.encode(note))

    def recognizer(image):
        raise AssertionError("OCR must not run when prompt text is supplied")

    export, skipped = import_saber(archive_path, recognizer, page_text={1: "Hello world"})
    assert skipped == 0
    sample = export.sessions[0].samples[0]
    assert sample.prompt.text == "Hello world"
    assert [(tag.identity, tag.stroke_ids, tag.attrs["recognizer"]) for tag in sample.tags] == [
        ("Hello", [0, 1], "prompt-text"),
        ("world", [2], "prompt-text"),
    ]
    assert all(tag.attrs["review"] == "pending" for tag in sample.tags)


def test_saber_accepts_one_prompt_line_per_written_line(tmp_path):
    archive_path = tmp_path / "lines.sba"
    strokes = [_stroke(12, 20), _stroke(20, 20), _stroke(65, 20)]
    note = {"v": 19, "z": [{"w": 900, "h": 1250, "s": strokes}]}
    with ZipFile(archive_path, "w") as archive:
        archive.writestr("main.sbn2", bson.BSON.encode(note))

    page_text = {1: ["Hello", "world"]}
    export, skipped = import_saber(archive_path, lambda image: "", page_text=page_text)
    assert skipped == 0
    sample = export.sessions[0].samples[0]
    assert sample.prompt.lines == ["Hello", "world"]
    assert [(tag.identity, tag.stroke_ids) for tag in sample.tags] == [
        ("Hello", [0, 1]),
        ("world", [2]),
    ]


def test_saber_accepts_mixed_point_widths():
    raw = {"pe": True, "p": [struct.pack("<fff", 2, 3, 0.25), struct.pack("<ff", 6, 8)]}
    stroke = _read_stroke(0, raw)
    assert stroke.points == [(2, 3, 0, 0.25), (6, 8, 0, 0.5)]
    assert not stroke.pressure_reported

    raw["pe"] = False
    stroke = _read_stroke(0, raw)
    assert stroke.points[0] == (2, 3, 0, 0.5)
    assert not stroke.pressure_reported


def test_saber_emits_symbol_tags_with_original_stroke_ids():
    def make(i, points):
        return Stroke(
            id=i,
            pointer_type="pen",
            points=[(float(x), float(y), 0.0, 0.5) for x, y in points],
        )

    paths = [
        [(7, 120), (4, 117), (4, 82), (7, 79)],  # 0 [
        [(0, 90), (9, 110)],
        [(9, 90), (0, 110)],  # 1-2 x
        [(14, 94), (21, 100)],
        [(21, 100), (14, 106)],  # 3-4 <
        [(24, 97), (32, 97)],
        [(24, 103), (32, 103)],  # 5-6 =
        [(36, 88), (42, 92), (43, 100), (42, 108), (36, 112)],  # 7 3
        [(46, 120), (49, 117), (49, 82), (46, 79)],  # 8 ]
    ]
    strokes = [make(i, points) for i, points in enumerate(paths)]
    tags, unaligned = _tag_words(strokes, lambda image: "", text="[x<=3]")
    assert unaligned == 0
    assert [(tag.identity, tag.unit_type, tag.stroke_ids) for tag in tags] == [
        ("[", "symbol", [0]),
        ("x", "word", [1, 2]),
        ("≤", "symbol", [3, 4, 5, 6]),
        ("3", "word", [7]),
        ("]", "symbol", [8]),
    ]
    assert all(tag.attrs["review"] == "pending" for tag in tags)
    assert all(tag.attrs["recognizer"] == "prompt-text" for tag in tags)
