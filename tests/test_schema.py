import copy
import json

import pytest

from hwclone.data._synthetic import make_export
from hwclone.schema import SchemaError, dump_export, load_export, shared_dir
from hwclone.schema.generate import main as generate_main
from hwclone.schema.generate import schema_text


def test_load_dict_and_roundtrip(tmp_path):
    d = make_export()
    exp = load_export(d)
    assert exp.sessions[0].samples[0].kind == "prose"
    p = tmp_path / "e.json"
    dump_export(exp, p)
    assert load_export(p) == exp
    assert load_export(str(p)).sessions[0].id == "sess0"


def test_error_has_json_path():
    d = make_export()
    d["sessions"][0]["samples"][0]["strokes"][0]["pointer_type"] = "foot"
    with pytest.raises(SchemaError) as e:
        load_export(d)
    assert "$.sessions[0].samples[0].strokes[0].pointer_type" in str(e.value)


def test_missing_field_and_extra_field():
    d = make_export()
    del d["sessions"][0]["device"]["px_per_mm"]
    load_export(d)  # has a default
    del d["sessions"][0]["canvas"]
    with pytest.raises(SchemaError, match=r"\$\.sessions\[0\]\.canvas"):
        load_export(d)
    d = make_export()
    d["bogus"] = 1
    with pytest.raises(SchemaError, match=r"bogus"):
        load_export(d)


def test_versions():
    d = make_export()
    d["schema_version"] = "1.7.0"
    assert load_export(copy.deepcopy(d))
    d["schema_version"] = "2.0.0"
    with pytest.raises(SchemaError, match="major"):
        load_export(d)


def test_bad_files(tmp_path):
    p = tmp_path / "bad.json"
    p.write_text("{nope")
    with pytest.raises(SchemaError, match="invalid JSON"):
        load_export(p)
    with pytest.raises(SchemaError, match="cannot read"):
        load_export(tmp_path / "missing.json")
    p.write_text("[1]")
    with pytest.raises(SchemaError, match="object"):
        load_export(p)


def test_generate_matches_shared_file(tmp_path):
    out = generate_main(tmp_path / "s.json")
    text = out.read_text(encoding="utf-8")
    assert text == schema_text() and text.endswith("\n")
    shared = shared_dir() / "recording.schema.json"
    assert json.loads(text) == json.loads(shared.read_text(encoding="utf-8"))
    assert json.loads(text)["title"] == "HwcloneExport"


def test_shared_dir_env(monkeypatch, tmp_path):
    monkeypatch.setenv("HWCLONE_SHARED", str(tmp_path))
    assert shared_dir() == tmp_path
    monkeypatch.delenv("HWCLONE_SHARED")
    assert (shared_dir() / "vocab.json").exists()
