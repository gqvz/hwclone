"""UnitBank: recorded symbol/component/char/word variants with context-weighted retrieval."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from hwclone.types import UnitSample

_CTX_WEIGHTS = {"prev": 2.0, "next": 2.0, "mode": 2.0}
_DEFAULT_CTX_WEIGHT = 1.5
_BASE_WEIGHT = 0.25


@dataclass
class _Entry:
    strokes: list[np.ndarray]
    context: dict[str, str]
    mode: str
    sample_id: str | None
    scale_mm: float | None


def resample_stroke(s: np.ndarray, n: int) -> np.ndarray:
    """Arc-length resample an (N,C) stroke to n points (all columns linearly interpolated)."""
    s = np.asarray(s, dtype=np.float64)
    if len(s) == 1 or n <= 1:
        return np.repeat(s[:1], max(n, 1), axis=0)
    seg = np.linalg.norm(np.diff(s[:, :2], axis=0), axis=1)
    d = np.concatenate([[0.0], np.cumsum(seg)])
    if d[-1] <= 1e-12:
        return np.repeat(s[:1], n, axis=0)
    q = np.linspace(0, d[-1], n)
    return np.stack([np.interp(q, d, s[:, c]) for c in range(s.shape[1])], axis=1)


def _as4(s: np.ndarray) -> np.ndarray:
    s = np.asarray(s, dtype=np.float64)
    if s.shape[1] >= 4:
        return s[:, :4].copy()
    out = np.full((len(s), 4), np.nan)
    out[:, : s.shape[1]] = s
    return out


@dataclass
class UnitBank:
    """Implements `types.UnitSource`.

    Retrieval weight of a stored variant = 0.25 + sum of weights of matching context keys
    (prev/next/mode: 2.0, any other key e.g. math context: 1.5); ``mode`` is compared with the
    variant's mode.  With probability ``blend_prob`` two distinct variants whose stroke counts
    match are arc-length-resampled to equal point counts and convexly blended.  Returned arrays
    are always fresh copies with light random affine + smooth jitter augmentation.
    """

    blend_prob: float = 0.3
    augment: bool = True
    aug_scale: float = 0.05
    aug_shear: float = 0.05
    aug_rot_deg: float = 2.0
    aug_jitter: float = 0.015  # canonical units
    lettering: str = "letters"
    gaps: dict[str, float] = field(default_factory=dict)
    _items: dict[tuple[str, str], list[_Entry]] = field(default_factory=dict)

    # ---- building
    def add(self, u: UnitSample) -> None:
        strokes = [_as4(s) for s in u.strokes if len(s)]
        if not strokes:
            return
        self._items.setdefault((u.unit_type, u.identity), []).append(
            _Entry(strokes, dict(u.context), u.mode, u.sample_id, u.scale_mm)
        )

    @staticmethod
    def _matches(e: _Entry, require: dict[str, str] | None) -> bool:
        return not require or all(e.context.get(k) == v for k, v in require.items())

    def _candidates(self, identity: str, kind: str, require: dict[str, str] | None) -> list[_Entry]:
        return [e for e in self._items.get((kind, identity), []) if self._matches(e, require)]

    def has(self, identity: str, kind: str, require: dict[str, str] | None = None) -> bool:
        """True if a variant exists; ``require`` restricts to variants whose context matches."""
        return bool(self._candidates(identity, kind, require))

    def count(self, identity: str, kind: str) -> int:
        return len(self._items.get((kind, identity), []))

    def identities(self, kind: str | None = None) -> list[str]:
        return sorted({i for (k, i) in self._items if kind is None or k == kind})

    def tagged_widths(self) -> dict[str, float]:
        """Measure reviewed lettering directly, without blending or alignment cuts."""
        widths = {}
        for (kind, text), entries in self._items.items():
            if kind != "char" or not text.isascii() or not text.isalpha():
                continue
            values = [
                float(np.ptp(np.vstack(e.strokes)[:, 0]))
                for e in entries
                if e.context.get("origin") == "tag"
            ]
            if values:
                widths[text] = max(float(np.median(values)), 0.20) + 0.16
        return widths

    def keys(self) -> list[tuple[str, str]]:
        return sorted(self._items)

    def __len__(self) -> int:
        return sum(len(v) for v in self._items.values())

    # ---- retrieval
    def _weights(self, entries: list[_Entry], context: dict[str, str] | None) -> np.ndarray:
        w = np.full(len(entries), _BASE_WEIGHT)
        if context:
            for i, e in enumerate(entries):
                for k, v in context.items():
                    have = e.mode if k == "mode" else e.context.get(k)
                    if have is not None and have == v:
                        w[i] += _CTX_WEIGHTS.get(k, _DEFAULT_CTX_WEIGHT)
        return w / w.sum()

    def sample(
        self,
        identity: str,
        kind: str,
        *,
        context: dict[str, str] | None = None,
        rng: np.random.Generator,
        require: dict[str, str] | None = None,
    ) -> list[np.ndarray] | None:
        entries = self._candidates(identity, kind, require)
        if not entries:
            return None
        if (
            self.lettering in ("context", "rhythm", "neural")
            and kind in ("char", "cluster")
            and context
        ):
            scores = [
                sum(e.context.get(k) == context[k] for k in ("prev", "next") if k in context)
                for e in entries
            ]
            best = max(scores)
            entries = [e for e, score in zip(entries, scores, strict=True) if score == best]
        p = self._weights(entries, context)
        i = int(rng.choice(len(entries), p=p))
        strokes = [s.copy() for s in entries[i].strokes]
        if len(entries) > 1 and rng.random() < self.blend_prob:
            p2 = p.copy()
            p2[i] = 0.0
            if p2.sum() > 0:
                j = int(rng.choice(len(entries), p=p2 / p2.sum()))
                other = entries[j].strokes
                if len(other) == len(strokes):
                    strokes = self._blend(strokes, other, float(rng.uniform(0.25, 0.75)))
        if self.augment:
            strokes = self._augment(strokes, rng)
        return strokes

    @staticmethod
    def _blend(a: list[np.ndarray], b: list[np.ndarray], t: float) -> list[np.ndarray]:
        out = []
        for sa, sb in zip(a, b, strict=True):
            n = max(len(sa), len(sb), 2)
            ra, rb = resample_stroke(sa, n), resample_stroke(sb, n)
            out.append((1 - t) * ra + t * rb)
        return out

    def _augment(self, strokes: list[np.ndarray], rng: np.random.Generator) -> list[np.ndarray]:
        allp = np.concatenate([s[:, :2] for s in strokes])
        c = allp.mean(0)
        sx = 1 + rng.uniform(-self.aug_scale, self.aug_scale)
        sy = 1 + rng.uniform(-self.aug_scale, self.aug_scale)
        sh = rng.uniform(-self.aug_shear, self.aug_shear)
        th = np.deg2rad(rng.uniform(-self.aug_rot_deg, self.aug_rot_deg))
        R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
        A = R @ np.array([[sx, sh], [0.0, sy]])
        out = []
        for s in strokes:
            s = s.copy()
            xy = (s[:, :2] - c) @ A.T + c
            n = len(s)
            if n > 2 and self.aug_jitter > 0:
                tt = np.linspace(0, 1, n)
                for a in range(2):
                    f = rng.uniform(0.5, 2.0)
                    xy[:, a] += self.aug_jitter * np.sin(2 * np.pi * f * tt + rng.uniform(0, 6.28))
            s[:, :2] = xy
            out.append(s)
        return out

    # ---- persistence
    def save(self, path: str | Path) -> Path:
        path = Path(path)
        if path.suffix != ".npz":
            path = path.with_suffix(".npz")
        path.parent.mkdir(parents=True, exist_ok=True)
        arrays: dict[str, np.ndarray] = {}
        meta = []
        for ei, (key, entries) in enumerate(sorted(self._items.items())):
            for ci, e in enumerate(entries):
                name = f"u{ei}_{ci}"
                for si, s in enumerate(e.strokes):
                    arrays[f"{name}_s{si}"] = s
                meta.append(
                    {
                        "name": name,
                        "kind": key[0],
                        "identity": key[1],
                        "n_strokes": len(e.strokes),
                        "context": e.context,
                        "mode": e.mode,
                        "sample_id": e.sample_id,
                        "scale_mm": e.scale_mm,
                    }
                )
        np.savez_compressed(path, allow_pickle=False, **arrays)
        doc = {
            "version": 1,
            "entries": meta,
            "params": {
                "lettering": self.lettering,
                "gaps": self.gaps,
                "blend_prob": self.blend_prob,
                "augment": self.augment,
                "aug_scale": self.aug_scale,
                "aug_shear": self.aug_shear,
                "aug_rot_deg": self.aug_rot_deg,
                "aug_jitter": self.aug_jitter,
            },
        }
        path.with_suffix(".json").write_text(json.dumps(doc, ensure_ascii=False, indent=1))
        return path

    @classmethod
    def load(cls, path: str | Path) -> UnitBank:
        path = Path(path)
        if path.suffix != ".npz":
            path = path.with_suffix(".npz")
        doc = json.loads(path.with_suffix(".json").read_text())
        bank = cls(**doc.get("params", {}))
        with np.load(path) as z:
            for m in doc["entries"]:
                strokes = [z[f"{m['name']}_s{i}"] for i in range(m["n_strokes"])]
                bank._items.setdefault((m["kind"], m["identity"]), []).append(
                    _Entry(strokes, m["context"], m["mode"], m["sample_id"], m["scale_mm"])
                )
        return bank


def calibrate_lettering(units: list[UnitSample]) -> float | None:
    """Re-anchor reviewed lettering when enough lowercase bodies give a physical scale.

    Long sloping lines can more than double the height inferred from vertical
    density. Use measured short letters instead, keeping the original paths.
    """
    letters = [
        u
        for u in units
        if u.context.get("origin") == "tag"
        and u.scale_mm
        and u.unit_type in ("char", "word", "cluster")
        and u.identity.isascii()
        and u.identity.isalpha()
    ]
    bodies: dict[str, list[float]] = {}
    for u in letters:
        assert u.scale_mm is not None
        if len(u.identity) == 1 and u.identity in "acemnorsuvwxz":
            height = float(np.ptp(np.vstack(u.strokes)[:, 1])) * u.scale_mm
            if 0.5 <= height <= 10:
                bodies.setdefault(u.identity, []).append(height)
    if len(bodies) < 5:
        return None
    xh = float(np.median([np.median(v) for v in bodies.values()]))
    for u in letters:
        assert u.scale_mm is not None
        y = np.vstack(u.strokes)[:, 1]
        if np.ptp(y) < 1e-6:
            continue
        bottom = -0.65 if any(c in "gjpqy" for c in u.identity) else 0.0
        tall = any(c.isupper() or c in "bdfhijkl" for c in u.identity)
        top = 1.8 if tall else 1.5 if "t" in u.identity else 1.0
        ideal = (top - bottom) / np.ptp(y)
        scale = float(np.clip(u.scale_mm / xh, 0.8 * ideal, 1.2 * ideal))
        for s in u.strokes:
            s[:, 0] *= scale
            s[:, 1] = (s[:, 1] - y.min()) * scale + bottom
        u.scale_mm /= scale
    return xh


def learn_rhythm(bank: UnitBank, units: list[UnitSample], xh: float | None) -> None:
    """Keep observed pen lifts inside joined samples and estimate boundary spacing."""
    from dataclasses import replace

    gaps: dict[str, list[float]] = {}
    for u in units:
        if u.context.get("origin") != "tag":
            continue
        if (
            u.unit_type == "word"
            and 2 <= len(u.identity) <= 4
            and u.identity.isalpha()
            and len(u.strokes) < len(u.identity)
        ):
            bank.add(replace(u, unit_type="cluster"))
        if xh and u.unit_type == "char" and "gap_mm" in u.context and "next" in u.context:
            gap = float(u.context["gap_mm"]) / xh
            for key in ("", u.identity, u.identity + u.context["next"]):
                gaps.setdefault(key, []).append(gap)
    if len(gaps.get("", [])) >= 8:
        for key in sorted(gaps, key=len):
            # Shrink rare pairs towards the left letter, then the writer.
            prior = bank.gaps.get(key[:-1], 0.16)
            weight = len(gaps[key]) / (len(gaps[key]) + 4)
            bank.gaps[key] = float(
                np.clip(prior + weight * (np.median(gaps[key]) - prior), 0.04, 0.42)
            )


def balance_words(units: list[UnitSample]) -> list[UnitSample]:
    """Limit repeated automatic examples per spelling and mode, keeping every manual tag."""
    ranked: dict[tuple[str, str], list[tuple[float, int]]] = {}
    for i, unit in enumerate(units):
        if unit.unit_type != "word" or not unit.context.get("auto_verifier"):
            continue
        scores = []
        for key in ("tight_score", "padded_score", "second_score"):
            if key in unit.context:
                try:
                    scores.append(float(unit.context[key]))
                except ValueError:
                    scores.append(0.0)
        ranked.setdefault((unit.identity, unit.mode), []).append((min(scores, default=0), i))
    discard = {
        i for group in ranked.values() for _, i in sorted(group, key=lambda pair: -pair[0])[8:]
    }
    return [u for i, u in enumerate(units) if i not in discard]


def build_bank(unit_samples: list[UnitSample], **kwargs) -> UnitBank:
    bank = UnitBank(**kwargs)
    for u in unit_samples:
        bank.add(u)
    return bank
