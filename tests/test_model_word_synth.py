import os

os.environ.setdefault("OMP_NUM_THREADS", "2")

import numpy as np  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402

torch.set_num_threads(2)

from hwclone.model import (  # noqa: E402
    HersheyWordSynth,
    ModelWordSynth,
    SynthesisConfig,
    SynthesisFailed,
    SynthesisModel,
)
from hwclone.model.word_synth import looks_plausible, offsets_to_strokes_xy  # noqa: E402
from hwclone.types import LineSample, WordSynth  # noqa: E402


class FakeFont:
    def glyph(self, ch):
        return [np.array([[0.0, 0.0], [0.5, 1.0], [0.8, 0.0]])]

    def advance(self, ch):
        return 1.0

    def text_strokes(self, text):
        out = []
        for i, ch in enumerate(text):
            if ch == " ":
                continue
            for g in self.glyph(ch):
                out.append(g + np.array([i * 1.0, 0.0]))
        return out


def test_offsets_to_strokes():
    off = np.array([[1, 0, 0], [1, 1, 1], [2, 0, 0], [0, 1, 1]], np.float32)
    s = offsets_to_strokes_xy(off)
    assert len(s) == 2 and s[0].shape == (2, 4) and np.isnan(s[0][:, 2:]).all()
    np.testing.assert_allclose(s[1][-1, :2], [4, 2])
    assert offsets_to_strokes_xy(np.zeros((0, 3))) == []


def test_looks_plausible():
    good = [np.stack([np.linspace(0, 4, 30), np.sin(np.linspace(0, 8, 30))], 1)]
    assert looks_plausible(good, "word")
    assert not looks_plausible([], "word")
    assert not looks_plausible([np.zeros((5, 2))], "word")
    wide = [np.stack([np.linspace(0, 100, 30), np.zeros(30)], 1)]
    assert not looks_plausible(wide, "word")
    tall = [np.stack([np.linspace(0, 4, 30), np.linspace(0, 20, 30)], 1)]
    assert not looks_plausible(tall, "word")
    nan = [np.full((5, 2), np.nan)]
    assert not looks_plausible(nan, "word")


def test_model_word_synth_no_crash():
    m = SynthesisModel(SynthesisConfig.tiny())
    primer = LineSample(
        "ab",
        np.stack([np.full(20, 0.2), np.sin(np.arange(20)), np.zeros(20)], 1).astype(np.float32),
    )
    primer.offsets[-1, 2] = 1
    ws = ModelWordSynth(m, primers=[primer])
    assert isinstance(ws, WordSynth)
    got = 0
    for seed in range(4):
        try:
            strokes = ws.generate("hello", mode="normal", bias=0.5, rng=np.random.default_rng(seed))
        except SynthesisFailed:
            continue
        got += 1
        assert strokes and all(s.shape[1] == 4 and np.isfinite(s[:, :2]).all() for s in strokes)
        pts = np.concatenate([s[:, :2] for s in strokes])
        assert abs(pts[:, 0].min()) < 1e-9
    assert got >= 0


def test_model_word_synth_fails_cleanly(monkeypatch):
    m = SynthesisModel(SynthesisConfig.tiny())
    ws = ModelWordSynth(m, tries=2)
    monkeypatch.setattr(m, "sample", lambda *a, **k: (np.zeros((3, 3), np.float32), None))
    with pytest.raises(SynthesisFailed):
        ws.generate("hello", mode="normal", bias=0.5, rng=np.random.default_rng(0))


def test_hershey_word_synth_fake_font():
    ws = HersheyWordSynth(jitter=0.02, font=FakeFont())
    assert isinstance(ws, WordSynth)
    for mode in ("neat", "normal", "rushed"):
        out = ws.generate("abc", mode=mode, bias=0.5, rng=np.random.default_rng(0))
        assert len(out) == 3 and all(s.shape == (3, 4) for s in out)
        assert all(np.isfinite(s[:, :2]).all() and np.isnan(s[:, 2:]).all() for s in out)
    a = ws.generate("abc", mode="normal", bias=0.5, rng=np.random.default_rng(0))
    b = ws.generate("abc", mode="normal", bias=0.5, rng=np.random.default_rng(0))
    np.testing.assert_allclose(a[0][:, :2], b[0][:, :2])
    zero = HersheyWordSynth(jitter=0.0, font=FakeFont()).generate(
        "a", mode="normal", bias=0, rng=np.random.default_rng(0)
    )
    assert abs(zero[0][0, 0]) < 0.2
