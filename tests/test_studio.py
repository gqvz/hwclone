"""Exercise the Studio worker across real serialization boundaries."""

import json
import os
import struct
import subprocess
import sys
from pathlib import Path
from zipfile import ZipFile

import pytest

from hwclone.data.dataset import build_line_samples
from hwclone.model.bank import UnitBank
from hwclone.schema import load_export
from hwclone.studio import dispatch


@pytest.mark.parametrize("other", [("World", 0.99), ("world", 0.35)])
def test_auto_words_requires_both_views_and_never_trains_prose(tmp_path, monkeypatch, other):
    class OCR:
        batch_size = 4
        checkpoint = "test"

        def batch(self, images):
            pytest.fail("Expected scored OCR")

        def scored_batch(self, images):
            if len(images) == 1:
                return [("Hello world", 0.62)]
            assert len(images) == 4
            assert images[1].width > images[0].width
            return [("Hello", 0.99), ("Hello", 0.91), ("world", 0.93), other]

    monkeypatch.setattr("hwclone.studio._ocr", OCR)
    note = tmp_path / "words.sbn"
    strokes = [{"p": [[x + i, 40 + i % 9] for i in range(14)]} for x in (10, 26, 90)]
    note.write_text(json.dumps({"z": [{"s": strokes}]}))
    req = dict(action="import", path=str(note), text="", ocr=True)
    assert dispatch(tmp_path, req)["info"]["approved"] == 0
    reply = dispatch(tmp_path, {**req, "auto_words": True})
    assert reply["info"]["approved"] == 1
    path = tmp_path / "notes" / reply["info"]["key"] / "ink.json"
    export = load_export(path)
    first, second = export.sessions[0].samples[0].tags
    assert first.attrs["line_score"] == "0.62"
    assert first.attrs["auto_verifier"] == "two-crops-v1"
    assert second.attrs["review"] == "pending"
    assert not build_line_samples([export])
    from hwclone.saber import verify_words

    for source in ("photo-import", "desktop-capture"):
        export.sessions[0].samples[0].prompt.source_ref = source
        assert verify_words(export, OCR()) == 0


def request(root, **data):
    result = subprocess.run(
        [sys.executable, "-m", "hwclone.studio"],
        input=json.dumps(data),
        capture_output=True,
        text=True,
        timeout=60,
        env={**os.environ, "HWCLONE_STUDIO": str(root), "OMP_NUM_THREADS": "2"},
    )
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout)


def test_plain_saber_import_uses_writer_context_and_retries_only_unresolved(tmp_path, monkeypatch):
    from hwclone import studio

    class Primary:
        batch_size = 16
        checkpoint = "primary"

        def batch(self, images):
            pytest.fail("Expected scored recognition")

        def scored_batch(self, images):
            if len(images) == 1:
                return [("Hello world", 0.9)]
            assert len(images) == 4
            return [("Hello", 0.98)] * 2 + [("other", 0.9)] * 2

    class Retry:
        batch_size = 16
        checkpoint = "retry"

        def scored_batch(self, images):
            assert len(images) == 2
            return [("world", 0.95)] * 2

    calls = []
    monkeypatch.delenv("HWCLONE_CONTEXT_MODEL", raising=False)
    monkeypatch.setattr(studio, "_writer_context", lambda writer, notes: calls.append(writer))
    monkeypatch.setattr(studio, "_ocr", Primary)
    monkeypatch.setattr(studio, "_cached_base", Retry)
    note = tmp_path / "ordinary.sbn"
    strokes = [{"p": [[x + i, 40 + i % 9] for i in range(14)]} for x in (10, 26, 90)]
    note.write_text(json.dumps({"z": [{"s": strokes}]}))
    page = dispatch(tmp_path, dict(action="import", path=str(note), writer="Ann"))
    assert calls == ["Ann"]
    assert page["info"]["approved"] == 2
    assert not page["verified"]
    assert [tag.attrs["checkpoint"] for tag in page["tags"]] == ["primary", "retry"]


def test_saber_to_review_to_recorded_word_output(tmp_path):
    bson = pytest.importorskip("bson")

    def pen(x):
        return {
            "ty": "fountainPen",
            "pe": True,
            "p": [struct.pack("<fff", x + i, 40 + i % 9, 0.4) for i in range(14)],
        }

    note = tmp_path / "Original.sba"
    raw = {"v": 19, "z": [{"s": [pen(10), {}, pen(26), pen(90)]}, {"s": [pen(7)]}]}
    with ZipFile(note, "w") as archive:
        archive.writestr("main.sbn2", bson.BSON.encode(raw))
    original = note.read_bytes()
    page = request(tmp_path, action="import", path=str(note), writer="Ann", text="hi there")
    key = page["info"]["key"]
    assert [s["id"] for s in page["strokes"]] == [0, 2, 3]
    assert [t["stroke_ids"] for t in page["tags"]] == [[0, 2], [3]]
    assert not request(tmp_path, action="open", key=key, index=1)["tags"]
    with pytest.raises(ValueError, match="Approve"):
        dispatch(tmp_path, dict(action="render", writer="Ann", text="Hi"))
    page["tags"][0].update(identity="Hi")
    page["tags"][0]["attrs"]["review"] = "approved"
    request(tmp_path, action="save", key=key, tags=page["tags"], verified=False, text="Hi there")
    saved = request(tmp_path, action="open", key=key)
    assert saved["info"]["approved"] == 1
    assert saved["strokes"] == page["strokes"]
    assert saved["tags"] == page["tags"]
    with pytest.raises(ValueError, match="Approve"):
        dispatch(tmp_path, dict(action="render", writer="Other", text="Hi"))
    result = request(tmp_path, action="render", writer="Ann", text="Hi there Hi")
    assert not result["cache_hit"]
    again = dispatch(tmp_path, dict(action="render", writer="Ann", text="Hi"))
    assert again["cache_hit"] and again["recorded_words"] == 1
    other = dispatch(tmp_path, dict(action="render", writer="Ann", text="Hi", lettering="context"))
    assert not other["cache_hit"]
    folder = Path(result["output"])
    assert result["recorded_words"] == 2
    bank = UnitBank.load(folder / "model/bank.npz")
    assert bank.identities("word") == ["Hi"]
    assert (folder / "document.pdf").read_bytes().startswith(b"%PDF")
    assert "<polyline" in (folder / "document.svg").read_text()
    assert (folder / "preview.png").read_bytes().startswith(b"\x89PNG")
    messy = dispatch(
        tmp_path,
        dict(
            action="render",
            writer="Ann",
            text="Hi there Hi",
            messiness=dict(corrections=3, drift=2, speed=1, ink=2),
        ),
    )
    assert messy["cache_hit"]
    assert "<polygon" in (Path(messy["output"]) / "document.svg").read_text()
    assert (Path(messy["output"]) / "source.md").read_text() == "Hi there Hi"
    for ballpoint in (False, True):
        previews = []
        for scanned in (False, True):
            rendered = dispatch(
                tmp_path,
                dict(
                    action="render",
                    writer="Ann",
                    text="Hi",
                    ballpoint=ballpoint,
                    scanned_copy=scanned,
                ),
            )
            assert rendered["cache_hit"]
            output = Path(rendered["output"])
            svg = (output / "document.svg").read_text()
            assert ("<polygon" if ballpoint else "<polyline") in svg
            pdf = (output / "document.pdf").read_bytes()
            assert (b"/DCTDecode" in pdf) == scanned
            previews.append((output / "preview.png").read_bytes())
        assert previews[0] != previews[1]
    assert note.read_bytes() == original
    path = tmp_path / "notes" / key / "ink.json"
    assert not build_line_samples([load_export(path)])
    save = dict(action="save", key=key, tags=saved["tags"], verified=True, text="Hi there")
    with pytest.raises(ValueError, match="remaining suggestions"):
        dispatch(tmp_path, save)
    saved["tags"][1]["attrs"]["review"] = "approved"
    dispatch(tmp_path, save)
    changed = dispatch(tmp_path, dict(action="render", writer="Ann", text="Hi there"))
    assert not changed["cache_hit"] and changed["recorded_words"] == 2
    assert [line.text for line in build_line_samples([load_export(path)])] == ["Hi there"]


def test_tablet_geometry_and_telemetry_survive_review(tmp_path):
    guide = "State machine"
    reference = dispatch(tmp_path, dict(action="guide", guide=guide))
    strokes = [
        {
            "id": i,
            "pointer_type": "pen",
            "pressure_reported": True,
            "points": [[x, y, j * 5, 0.4] for j, (x, y) in enumerate(path)],
            "telemetry": [[-5, 8, 0]] * len(path),
        }
        for i, path in enumerate(reference["paths"])
    ]
    result = dispatch(
        tmp_path,
        dict(
            action="capture",
            text="",
            strokes=strokes,
            guide=guide,
            device="Test pen",
            size=[800, 450],
            ppm=4,
        ),
    )
    key = result["info"]["key"]
    assert result["diagram"] and len(result["tags"]) == len(strokes)
    assert not result["info"]["approved"]
    for tag in result["tags"]:
        tag.attrs["review"] = "approved"
    dispatch(
        tmp_path, dict(action="save", text=guide, key=key, tags=result["tags"], verified=False)
    )
    recording = load_export(tmp_path / "notes" / key / "ink.json")
    sample = recording.sessions[0].samples[0]
    assert sample.strokes[1].telemetry[0] == (-5, 8, 0)
    assert sample.strokes[1].points[1][2:] == (5, 0.4)
    assert sample.tags[0].attrs["reference"] == guide


def test_prompt_alternatives_and_no_image_ingestion(tmp_path):
    for category in ("Prose", "Letters", "Joins", "Math", "Symbols"):
        req = dict(action="prompt", category=category)
        prompt = dispatch(tmp_path, req)["text"]
        assert prompt and dispatch(tmp_path, {**req, "previous": prompt})["text"] != prompt
    with pytest.raises(ValueError, match="Saber note"):
        dispatch(tmp_path, dict(action="import", path="paper.jpg", text=""))
    assert not dispatch(tmp_path, {"action": "list"})["library"]


def test_letter_drill_composes_new_words_only_after_review(tmp_path):
    strokes = [
        {
            "id": i,
            "pointer_type": "pen",
            "points": [[x, 20, 0, 0.5], [x + 4, 8, 5, 0.5], [x + 9, 18, 10, 0.5]],
        }
        for i, x in enumerate(range(10, 160, 30))
    ]
    page = dispatch(
        tmp_path,
        dict(
            action="capture",
            text="a c e n o",
            strokes=strokes,
            device="Test pen",
            size=[200, 100],
            ppm=4,
        ),
    )
    tags = page["tags"]
    assert [t.identity for t in tags if t.unit_type == "char"] == list("aceno")
    for t in tags:
        t.attrs["review"] = "approved"
    key = page["info"]["key"]
    dispatch(tmp_path, dict(action="save", key=key, text=page["text"], tags=tags, verified=False))
    rendered = dispatch(tmp_path, dict(action="render", text="ocean. canoe cake B"))
    assert rendered["recorded_words"] == 0
    assert rendered["composed_words"] == 2
    assert rendered["mixed_words"] == 1
    assert rendered["font_words"] == 1
    assert rendered["missing_letters"] == ["B", "k"]
    stats = json.loads((Path(rendered["output"]) / "model/style_stats.json").read_text())
    assert stats["x_height_mm"] == pytest.approx(3)
    tags[0].attrs["review"] = "pending"
    dispatch(tmp_path, dict(action="save", key=key, text=page["text"], tags=tags, verified=False))
    result = dispatch(tmp_path, dict(action="render", text="ocean"))
    assert result["composed_words"] == 0
    assert result["mixed_words"] == 1
    assert result["missing_letters"] == ["a"]
