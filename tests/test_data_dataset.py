import numpy as np
import pytest
import torch

from hwclone.data import IAM_DOWNLOAD_INSTRUCTIONS, load_iam_ondb
from hwclone.data._synthetic import make_export
from hwclone.data.alphabet_compat import VOCAB_SIZE, CompatAlphabet
from hwclone.data.dataset import LineDataset, build_line_samples
from hwclone.schema import load_export


def test_build_line_samples_prose_and_free():
    exps = [
        load_export(make_export(["hello world", "again pen"], seed=1)),
        load_export(make_export(["free text here"], kind="free", mode="rushed")),
        load_export(make_export(["math", "stuff"], kind="math")),
    ]
    out = build_line_samples(exps)
    assert [s.text for s in out] == ["hello world", "again pen", "free text here"]
    assert out[2].mode == "rushed" and out[0].source == "user"
    assert out[0].offsets.dtype == np.float32 and out[0].offsets.shape[1] == 3
    assert abs(out[0].scale_mm - 2.6) < 0.5
    # offsets are canonical: baseline-relative heights of order 1
    assert 5 < np.abs(out[0].offsets[:, 0]).sum() < 100
    assert len(build_line_samples(exps, include=("math",))) == 2
    assert build_line_samples(exps, include=("diagram",)) == []


def test_v3_line_sample_source_gates():
    photo = make_export(["hello world"])
    photo["sessions"][0]["samples"][0]["prompt"]["source_ref"] = "photo-import"
    saber = make_export(["hello world"])
    saber["sessions"][0]["samples"][0]["prompt"]["source_ref"] = "saber-import"
    desktop = make_export(["hello world"])
    desktop["sessions"][0]["samples"][0]["prompt"]["source_ref"] = "desktop-capture"
    assert build_line_samples([load_export(photo)]) == []
    assert build_line_samples([load_export(saber)]) == []
    assert build_line_samples([load_export(desktop)]) == []
    reviewed = load_export(saber)
    reviewed.sessions[0].samples[0].reviewed = True
    assert len(build_line_samples([reviewed])) == 1


def test_dataset_collate_shapes_and_masks():
    exps = [load_export(make_export(["hello world", "a longer second line here"]))]
    samples = build_line_samples(exps)
    samples[1].mode = "neat"
    ds = LineDataset(samples)
    assert len(ds) == 2
    batch = LineDataset.collate([ds[0], ds[1]])
    assert set(batch) == {"offsets", "offset_mask", "chars", "char_mask", "mode"}
    t = max(len(s.offsets) for s in samples)
    u = max(len(s.text) for s in samples)
    assert batch["offsets"].shape == (2, t, 3) and batch["offsets"].dtype == torch.float32
    assert batch["offset_mask"].shape == (2, t)
    assert batch["chars"].shape == (2, u) and batch["chars"].dtype == torch.long
    assert batch["mode"].tolist() == [1, 0]
    for i, s in enumerate(samples):
        assert batch["offset_mask"][i].sum() == len(s.offsets)
        assert batch["char_mask"][i].sum() == len(s.text)
        assert (batch["offsets"][i, len(s.offsets) :] == 0).all()
        assert (batch["chars"][i, len(s.text) :] == 0).all()
        assert (batch["chars"][i, : len(s.text)] > 0).all()
    dl = ds.loader(batch_size=2, shuffle=False)
    assert next(iter(dl))["chars"].shape == (2, u)


def test_alphabet_compat():
    a = CompatAlphabet()
    assert a.encode(" ~é") == [2, 96, 1]
    assert a.decode(a.encode("Hi there!")) == "Hi there!"
    assert len(a) == VOCAB_SIZE == 97


def _write_fake_iam(root, with_bad=True):
    ls = root / "lineStrokes" / "a01" / "a01-000"
    asc = root / "ascii" / "a01" / "a01-000"
    ls.mkdir(parents=True)
    asc.mkdir(parents=True)
    (asc / "a01-000u.txt").write_text(
        "O0: ignored\n\nCSR:\nA MOVE to stop Mr.\nnominating any more\n\n", encoding="latin-1"
    )
    # y-down strokes: a few 'o' loops with 2.6-unit x-height, 100 units per mm style
    for n in (1, 2):
        strokes = []
        for k in range(6):
            a = np.linspace(0, 2 * np.pi, 20)
            xs = 200 * k + 80 * np.cos(a) + 80
            ys = 1000 - 80 * (np.sin(a) + 1)  # y down: baseline at 1000
            pts = "".join(
                f'<Point x="{int(x)}" y="{int(y)}" time="{k + i * 0.01:.3f}"/>'
                for i, (x, y) in enumerate(zip(xs, ys, strict=True))
            )
            strokes.append(f'<Stroke colour="black">{pts}</Stroke>')
        (ls / f"a01-000u-0{n}.xml").write_text(
            "<WhiteboardCaptureSession><StrokeSet>" + "".join(strokes) + "</StrokeSet>"
            "</WhiteboardCaptureSession>"
        )
    if with_bad:
        (ls / "a01-000u-03.xml").write_text("<not xml")
        (ls / "a01-000u-04.xml").write_text("<a><StrokeSet/></a>")


def test_load_fake_iam(tmp_path):
    _write_fake_iam(tmp_path)
    with pytest.warns(UserWarning):
        out = list(load_iam_ondb(tmp_path))
    assert [s.text for s in out] == ["A MOVE to stop Mr.", "nominating any more"]
    s = out[0]
    assert s.source == "iam" and s.sample_id == "a01-000u-01" and s.offsets.shape[1] == 3
    pts = np.cumsum(s.offsets[:, :2], axis=0)
    # circles of diameter 160 -> x-height normalised to ~1 (y flipped to up)
    assert 0.7 < np.ptp(pts[:, 1]) < 1.4 and pts[:, 1].min() > -0.6
    assert s.offsets[:, 2].sum() == 6


def test_iam_missing_root_gives_instructions(tmp_path):
    with pytest.raises(FileNotFoundError, match="IAM-OnDB"):
        list(load_iam_ondb(tmp_path))
    assert "lineStrokes-all.tar.gz" in IAM_DOWNLOAD_INSTRUCTIONS
    assert (
        "fki.tic.heia-fr.ch/databases/iam-on-line-handwriting-database" in IAM_DOWNLOAD_INSTRUCTIONS
    )
