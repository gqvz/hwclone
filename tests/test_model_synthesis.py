import os

os.environ.setdefault("OMP_NUM_THREADS", "2")

import json  # noqa: E402

import numpy as np  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402

torch.set_num_threads(2)

from hwclone.model import (  # noqa: E402
    Alphabet,
    SynthesisConfig,
    SynthesisModel,
    TrainConfig,
    finetune,
    load_checkpoint,
    save_checkpoint,
    train,
)
from hwclone.model.train import collate_line_samples  # noqa: E402
from hwclone.types import LineSample  # noqa: E402

TEXTS = ["ab", "ba", "abc", "cab", "a b", "bc", "cc", "aa"]


def toy_samples(n=8, seed=0):
    rng = np.random.default_rng(seed)
    out = []
    for i in range(n):
        text = TEXTS[i % len(TEXTS)]
        T = 14 * len(text) + int(rng.integers(0, 6))
        t = np.linspace(0, 2 * np.pi * len(text), T)
        off = np.stack([0.15 + 0.02 * rng.standard_normal(T), 0.3 * np.cos(t), np.zeros(T)], 1)
        off[T // 2, 2] = 1
        off[-1, 2] = 1
        out.append(
            LineSample(
                text=text, offsets=off.astype(np.float32), mode=["neat", "normal", "rushed"][i % 3]
            )
        )
    return out


def tiny_model(samples=None):
    m = SynthesisModel(SynthesisConfig.tiny())
    m.set_normalization(samples or toy_samples())
    return m


def test_alphabet_roundtrip():
    a = Alphabet()
    assert a.size == 97
    assert a.encode(" ") == [2] and a.encode("~") == [96] and a.encode("é") == [1]
    s = "Hello, World! 123 ~"
    assert a.decode(a.encode(s)) == s
    assert a.decode([0, 0] + a.encode("x")) == "x"


def test_collate_shapes_and_truncate():
    samples = toy_samples()
    b = collate_line_samples(samples)
    assert b["offsets"].shape[0] == 8 and b["offsets"].shape[2] == 3
    assert b["chars"].dtype == torch.long and b["mode"].shape == (8,)
    assert b["offset_mask"].sum() == sum(len(s.offsets) for s in samples)
    b2 = collate_line_samples(samples, max_len=10)
    assert b2["offsets"].shape[1] == 10
    assert (b2["offsets"][:, 9, 2] == 1).all()


def test_forward_shapes_and_loss_finite():
    m = tiny_model()
    b = collate_line_samples(toy_samples())
    raw, phi = m(b["offsets"], b["chars"], b["char_mask"], b["mode"])
    T, U = b["offsets"].shape[1], b["chars"].shape[1]
    assert raw.shape == (8, T, 1 + 6 * 2)
    assert phi.shape == (8, T, U)
    loss = m.loss(b)
    assert loss.ndim == 0 and torch.isfinite(loss)
    loss.backward()
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in m.parameters())


def test_multilayer_forward():
    cfg = SynthesisConfig(hidden=8, layers=3, mixtures=2, window_k=2, mode_emb=2)
    m = SynthesisModel(cfg)
    m.set_normalization(toy_samples())
    b = collate_line_samples(toy_samples(2))
    assert torch.isfinite(m.loss(b))
    off, phi = m.sample("ab", max_steps=10, seed=0)
    assert off.shape[1] == 3


def test_loss_decreases(tmp_path):
    samples = toy_samples()
    m = tiny_model(samples)
    cfg = TrainConfig(
        steps=30,
        batch_size=4,
        lr=1e-2,
        ckpt_every=15,
        out_dir=tmp_path,
        log_every=100,
        val_every=15,
    )
    batch = collate_line_samples(samples)
    with torch.no_grad():
        before = float(m.loss(batch))
    best = train(m, samples, samples[:3], cfg)
    with torch.no_grad():
        after = float(m.loss(batch))
    assert after < before - 0.1
    assert best.exists() and (tmp_path / "last.pt").exists()
    lines = [json.loads(x) for x in (tmp_path / "metrics.jsonl").read_text().splitlines()]
    assert len(lines) == 30 and "val_loss" in lines[14]


def test_sample_wellformed_maxsteps_and_seed():
    m = tiny_model()
    off, phi = m.sample("abc", mode="neat", bias=0.5, max_steps=25, seed=1)
    assert off.dtype == np.float32 and off.shape[1] == 3 and 1 <= len(off) <= 25
    assert np.isfinite(off).all() and set(np.unique(off[:, 2])) <= {0.0, 1.0}
    assert phi.shape == (len(off), 3)
    off2, _ = m.sample("abc", mode="neat", bias=0.5, max_steps=25, seed=1)
    np.testing.assert_array_equal(off, off2)
    # default max_steps = 40*len+50
    off3, _ = m.sample("a", seed=0)
    assert len(off3) <= 90


def test_bias_reduces_variance():
    m = tiny_model()
    # amplify the output noise so the effect is visible on an untrained net
    with torch.no_grad():
        m.head.bias[1 + 6 : 1 + 6 + 4].zero_()
    v0 = np.mean([m.sample("ab", bias=0.0, max_steps=60, seed=s)[0][:, :2].std() for s in range(6)])
    v5 = np.mean([m.sample("ab", bias=5.0, max_steps=60, seed=s)[0][:, :2].std() for s in range(6)])
    assert v5 < v0


def test_priming_runs():
    samples = toy_samples()
    m = tiny_model(samples)
    off, phi = m.sample("ab", prime=samples[2], max_steps=15, seed=3)
    assert np.isfinite(off).all() and phi.shape[1] == 2


def test_attention_shape_and_normalization():
    samples = toy_samples()
    m = tiny_model(samples)
    s = samples[2]
    phi = m.attention(s.text, s.offsets)
    assert phi.shape == (len(s.offsets), len(s.text)) and (phi >= 0).all()
    n = m.attention(s.text, s.offsets, normalize=True)
    assert (n.sum(1) <= 1 + 1e-5).all()


def test_checkpoint_roundtrip(tmp_path):
    samples = toy_samples()
    m = tiny_model(samples)
    p = save_checkpoint(m, tmp_path / "c.pt", step=7)
    m2 = load_checkpoint(p)
    a, _ = m.sample("abc", seed=5, max_steps=30)
    b, _ = m2.sample("abc", seed=5, max_steps=30)
    np.testing.assert_allclose(a, b)
    assert torch.allclose(m.norm_std, m2.norm_std)
    batch = collate_line_samples(samples)
    assert torch.allclose(m.loss(batch), m2.loss(batch))


def test_finetune_two_steps(tmp_path):
    samples = toy_samples()
    m = tiny_model(samples)
    ck = save_checkpoint(m, tmp_path / "pre.pt")
    before = {k: v.clone() for k, v in m.state_dict().items()}
    best = finetune(ck, samples, tmp_path / "ft", steps=2, lr=1e-3, batch_size=4)
    m2 = load_checkpoint(best)
    sd = m2.state_dict()
    # lstm1 + window frozen, head changed
    assert torch.equal(sd["lstm1.weight_ih"], before["lstm1.weight_ih"])
    assert torch.equal(sd["window.weight"], before["window.weight"])
    assert not torch.equal(sd["head.weight"], before["head.weight"])
    assert torch.equal(sd["norm_std"], before["norm_std"])


def test_train_without_val(tmp_path):
    samples = toy_samples()
    m = SynthesisModel(SynthesisConfig.tiny())
    cfg = TrainConfig(steps=3, batch_size=4, ckpt_every=2, out_dir=tmp_path, log_every=100)
    assert train(m, samples, None, cfg).exists()
    assert bool(m.norm_set.item())


def test_bad_checkpoint_kind(tmp_path):
    torch.save({"kind": "other"}, tmp_path / "x.pt")
    with pytest.raises(ValueError):
        load_checkpoint(tmp_path / "x.pt")
