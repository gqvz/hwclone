import json

import pytest

from hwclone.saber import import_saber


def stroke(x=1):
    return {
        "ty": "fountainPen",
        "pe": True,
        "p": [[x + i, 2 + i, 0.4 + i / 10] for i in range(5)],
    }


def test_legacy_json_import_and_missing_page_prompt_retains_ink(tmp_path):
    path = tmp_path / "legacy.sbn"
    path.write_text(
        json.dumps(
            {
                "z": [
                    {"w": 900, "h": 1200, "s": [stroke()]},
                    {"w": 900, "h": 1200, "s": [stroke(5)]},
                ]
            }
        )
    )
    calls = []
    export, skipped = import_saber(
        path, lambda image: calls.append(image) or "word", page_text={1: "word"}
    )
    assert skipped == 0
    assert len(calls) == 0
    assert [len(session.samples[0].strokes) for session in export.sessions] == [1, 1]
    assert export.sessions[0].samples[0].tags[0].stroke_ids == [0]
    assert not export.sessions[1].samples[0].tags
    assert export.sessions[1].samples[0].prompt.text == "Saber import, page 2"
    assert [session.notes for session in export.sessions] == ["Saber • page 1", "Saber • page 2"]


def test_empty_page_text_mapping_never_calls_ocr(tmp_path):
    path = tmp_path / "legacy.sbn"
    path.write_text(json.dumps({"z": [{"s": [stroke()]}]}))
    export, skipped = import_saber(path, lambda _: pytest.fail("OCR must not run"), page_text={})
    assert skipped == 0
    assert not export.sessions[0].samples[0].tags


def test_direct_bson_import(tmp_path):
    bson = pytest.importorskip("bson")
    path = tmp_path / "direct.sbn2"
    path.write_bytes(bson.BSON.encode({"z": [{"w": 800, "h": 1000, "s": [stroke()]}]}))
    export, _ = import_saber(path, lambda _: "")
    assert len(export.sessions[0].samples[0].strokes) == 1


@pytest.mark.parametrize("data", [b"{", b"[]"])
def test_invalid_legacy_json_has_clear_error(tmp_path, data):
    path = tmp_path / "invalid.sbn"
    path.write_bytes(data)
    with pytest.raises(ValueError, match="legacy Saber JSON|root"):
        import_saber(path, lambda _: "")


def test_reject_oversized_file(tmp_path):
    from hwclone.saber import MAX_NOTE_BYTES, _read_note

    path = tmp_path / "huge.sbn2"
    with path.open("wb") as stream:
        stream.truncate(MAX_NOTE_BYTES + 1)
    with pytest.raises(ValueError, match="64 MiB"):
        _read_note(path)
