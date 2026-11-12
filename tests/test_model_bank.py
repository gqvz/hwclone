import numpy as np

from hwclone.model import UnitBank, build_bank
from hwclone.model.bank import resample_stroke
from hwclone.types import UnitSample


def stroke(n, off=0.0, nan_t=True):
    t = np.linspace(0, 1, n)
    s = np.stack(
        [t * 2 + off, np.sin(3 * t), t if not nan_t else np.full(n, np.nan), np.full(n, np.nan)], 1
    )
    return s


def us(identity="a", kind="symbol", n_strokes=1, off=0.0, **ctx):
    mode = ctx.pop("mode", "normal")
    return UnitSample(
        identity,
        kind,
        [stroke(10 + 3 * i, off + i) for i in range(n_strokes)],
        context=ctx,
        mode=mode,
    )


def rng(s=0):
    return np.random.default_rng(s)


def test_add_has_sample_copy():
    b = UnitBank()
    assert not b.has("a", "symbol") and b.sample("a", "symbol", context=None, rng=rng()) is None
    u = us()
    b.add(u)
    assert b.has("a", "symbol") and not b.has("a", "word") and len(b) == 1
    out = b.sample("a", "symbol", context=None, rng=rng())
    assert out[0].shape == (10, 4)
    assert out[0] is not u.strokes[0] and not np.shares_memory(
        out[0], b._items[("symbol", "a")][0].strokes[0]
    )
    out[0][:] = 99  # mutating result must not corrupt the bank
    assert np.nanmax(b._items[("symbol", "a")][0].strokes[0]) < 50


def test_no_augment_returns_equal_copy():
    b = UnitBank(augment=False, blend_prob=0.0)
    u = us()
    b.add(u)
    out = b.sample("a", "symbol", context=None, rng=rng())
    np.testing.assert_allclose(out[0][:, :2], u.strokes[0][:, :2])


def test_augmentation_is_small():
    b = UnitBank(blend_prob=0.0)
    b.add(us())
    base = b._items[("symbol", "a")][0].strokes[0][:, :2]
    d = [
        np.abs(b.sample("a", "symbol", context=None, rng=rng(i))[0][:, :2] - base).max()
        for i in range(20)
    ]
    assert max(d) < 0.3 and max(d) > 0


def test_context_weighting():
    b = UnitBank(augment=False, blend_prob=0.0)
    b.add(us(off=0.0, prev="x"))
    b.add(us(off=100.0, prev="y", next="z"))
    hits = 0
    for i in range(200):
        s = b.sample("a", "symbol", context={"prev": "y", "next": "z"}, rng=rng(i))
        hits += s[0][0, 0] > 50
    assert hits > 150
    hits = sum(
        b.sample("a", "symbol", context={"prev": "x"}, rng=rng(i))[0][0, 0] < 50 for i in range(200)
    )
    assert hits > 120
    # mode matching
    b2 = UnitBank(augment=False, blend_prob=0.0)
    b2.add(us(off=0.0, mode="neat"))
    b2.add(us(off=100.0, mode="rushed"))
    hits = sum(
        b2.sample("a", "symbol", context={"mode": "rushed"}, rng=rng(i))[0][0, 0] > 50
        for i in range(200)
    )
    assert hits > 150


def test_blending_and_mismatch():
    b = UnitBank(augment=False, blend_prob=1.0)
    b.add(us(off=0.0, n_strokes=2))
    b.add(us(off=10.0, n_strokes=2))
    out = b.sample("a", "symbol", context=None, rng=rng(1))
    assert len(out) == 2
    # blended start lies strictly between the two variants
    assert 0.0 < out[0][0, 0] < 10.0
    # stroke-count mismatch: no crash, returns one of the originals
    b = UnitBank(augment=False, blend_prob=1.0)
    b.add(us(off=0.0, n_strokes=1))
    b.add(us(off=10.0, n_strokes=3))
    for i in range(10):
        out = b.sample("a", "symbol", context=None, rng=rng(i))
        assert len(out) in (1, 3)


def test_resample_stroke():
    s = stroke(7)
    r = resample_stroke(s, 20)
    assert r.shape == (20, 4)
    np.testing.assert_allclose(r[0, :2], s[0, :2])
    np.testing.assert_allclose(r[-1, :2], s[-1, :2])
    assert resample_stroke(s[:1], 5).shape == (5, 4)


def test_save_load_roundtrip(tmp_path):
    b = build_bank(
        [
            us("a", n_strokes=2, prev="x"),
            us("a", off=3.0),
            us("R", "component"),
            us("∫", mode="neat"),
        ]
    )
    assert b.identities() == ["R", "a", "∫"] and b.identities("component") == ["R"]
    p = b.save(tmp_path / "bank")
    assert p.suffix == ".npz" and (tmp_path / "bank.json").exists()
    c = UnitBank.load(p)
    assert len(c) == 4 and c.has("∫", "symbol") and c.has("R", "component")
    ea, eb = b._items[("symbol", "a")], c._items[("symbol", "a")]
    assert eb[0].context == {"prev": "x"} and len(eb[0].strokes) == 2
    np.testing.assert_allclose(ea[0].strokes[1], eb[0].strokes[1])
    assert c._items[("symbol", "∫")][0].mode == "neat"


def test_unit_source_protocol():
    from hwclone.types import UnitSource

    assert isinstance(UnitBank(), UnitSource)


def test_require_filter_and_origin_roundtrip(tmp_path):
    import numpy as np

    from hwclone.model.bank import UnitBank
    from hwclone.types import UnitSample

    def mk(origin, x):
        st = np.array([[0, 0, np.nan, np.nan], [x, 1, np.nan, np.nan]], float)
        return UnitSample("e", "char", [st], context={"origin": origin})

    b = UnitBank(augment=False, blend_prob=0.0)
    b.add(mk("align_heuristic", 5.0))
    assert b.has("e", "char") and not b.has("e", "char", require={"origin": "tag"})
    rng = np.random.default_rng(0)
    assert b.sample("e", "char", context=None, rng=rng, require={"origin": "tag"}) is None
    b.add(mk("tag", 1.0))
    for _ in range(10):
        s = b.sample("e", "char", context=None, rng=rng, require={"origin": "tag"})
        assert s[0][1, 0] == 1.0
    b2 = UnitBank.load(b.save(tmp_path / "b"))
    assert b2.has("e", "char", require={"origin": "tag"})
    assert sorted(e.context["origin"] for e in b2._items[("char", "e")]) == [
        "align_heuristic",
        "tag",
    ]
