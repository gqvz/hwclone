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
    folder = Path(result["output"])
    assert result["recorded_words"] == 2
    bank = UnitBank.load(folder / "model/bank.npz")
    assert bank.identities("word") == ["Hi"]
    assert (folder / "document.pdf").read_bytes().startswith(b"%PDF")
    assert "<polyline" in (folder / "document.svg").read_text()
    assert (folder / "preview.png").read_bytes().startswith(b"\x89PNG")
    assert note.read_bytes() == original
    path = tmp_path / "notes" / key / "ink.json"
    assert not build_line_samples([load_export(path)])
    save = dict(action="save", key=key, tags=saved["tags"], verified=True, text="Hi there")
    with pytest.raises(ValueError, match="remaining suggestions"):
        dispatch(tmp_path, save)
    saved["tags"][1]["attrs"]["review"] = "approved"
    dispatch(tmp_path, save)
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
    for category in ("Prose", "Math", "Symbols"):
        req = dict(action="prompt", category=category)
        prompt = dispatch(tmp_path, req)["text"]
        assert prompt and dispatch(tmp_path, {**req, "previous": prompt})["text"] != prompt
    with pytest.raises(ValueError, match="Saber note"):
        dispatch(tmp_path, dict(action="import", path="paper.jpg", text=""))
    assert not dispatch(tmp_path, {"action": "list"})["library"]
