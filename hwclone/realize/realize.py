"""PageModel -> InkDocument: route units to handwriting sources and fit them to the page."""

from __future__ import annotations

import hashlib
import logging
import warnings
from dataclasses import dataclass, field
from itertools import groupby
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from hwclone.realize import fit, procedural
from hwclone.realize.messiness import Messiness, marked_edits, roughen_line
from hwclone.realize.realism import (
    RealismParams,
    apply_fatigue,
    apply_layout_realism,
    freehand_curve,
    prose_rhythm,
    tilt_sign,
)
from hwclone.types import (
    InkDocument,
    InkPage,
    LineStyler,
    ModeT,
    PageModel,
    PenStroke,
    StyleStats,
    Unit,
    UnitSource,
    WordSynth,
)

log = logging.getLogger(__name__)

if TYPE_CHECKING:
    from hwclone.model.line_decoder import LineDecoder

MIN_STYLE_MM = 3.0  # strokes shorter than this are never line-styled
MIN_STYLE_SYMBOL_MM = 8.0  # ... nor glyph strokes (letters, digits, small operators) below this


# ----------------------------------------------------------------------------- config / resources
@dataclass
class RealizeConfig:
    bias: float = 0.6
    mode: ModeT = "normal"
    realism: bool = True
    seed: int = 0
    pen_width_mm: float = 0.45
    speed_from_stats: bool = True
    messiness: Messiness = field(default_factory=Messiness)


@dataclass
class Resources:
    word_synth: WordSynth
    units: UnitSource | None = None
    line_styler: LineStyler | None = None
    stats: StyleStats = field(default_factory=StyleStats)
    decoder: LineDecoder | None = None

    @classmethod
    def default(cls) -> Resources:
        from hwclone.model.linestyle import LineStyle
        from hwclone.model.word_synth import HersheyWordSynth

        return cls(HersheyWordSynth(), None, LineStyle.default(), StyleStats())

    @classmethod
    def load(cls, model_dir: str | Path) -> Resources:
        """Load whatever exists in ``model_dir``; missing/broken parts fall back to defaults."""
        d = Path(model_dir)
        res = cls.default()
        ck = d / "synthesis.pt"
        if ck.exists():
            try:
                from hwclone.model.train import load_checkpoint
                from hwclone.model.word_synth import ModelWordSynth

                res.word_synth = ModelWordSynth(load_checkpoint(ck))
            except Exception as e:  # pragma: no cover - depends on checkpoint
                warnings.warn(f"could not load {ck}: {e}; using Hershey fallback", stacklevel=2)
        for name in ("bank.npz", "bank.json"):
            if (d / name).exists():
                try:
                    from hwclone.model.bank import UnitBank

                    res.units = UnitBank.load(d / name)
                    break
                except Exception as e:  # pragma: no cover
                    warnings.warn(f"could not load {name}: {e}", stacklevel=2)
        if (d / "linestyle.json").exists():
            try:
                from hwclone.model.linestyle import LineStyle

                res.line_styler = LineStyle.load(d / "linestyle.json")
            except Exception as e:  # pragma: no cover
                warnings.warn(f"could not load linestyle.json: {e}", stacklevel=2)
        if (d / "style_stats.json").exists():
            try:
                res.stats = StyleStats.load(d / "style_stats.json")
            except Exception as e:  # pragma: no cover
                warnings.warn(f"could not load style_stats.json: {e}", stacklevel=2)
        if getattr(res.units, "lettering", None) == "neural":
            from hwclone.model.line_decoder import LineDecoder

            res.decoder = LineDecoder.load(d / "line_decoder.pt")
        return res


# ------------------------------------------------------------------ fallbacks (patchable)
_FONTS: dict[str, object] = {}


def _font(name: str):
    if name not in _FONTS:
        from hwclone.synth.hershey import HersheyFont

        _FONTS[name] = HersheyFont(name)
    return _FONTS[name]


def _hershey_glyph(ch: str) -> list[np.ndarray] | None:
    """Hershey glyph for ``ch`` (ASCII via futural, Greek via 'greek'), canonical units, or None."""
    try:
        if len(ch) != 1 or ch.isspace() or (ord(ch) < 127 and ord(ch) <= 32):
            return None
        g = _font("futural").glyph(ch)  # HersheyFont handles Greek itself
    except Exception:
        return None
    g = fit.to4(g)
    return g or None


def _hershey_word(
    text: str, rng: np.random.Generator, mode: ModeT, bias: float
) -> list[np.ndarray]:
    try:
        from hwclone.model.word_synth import HersheyWordSynth

        return HersheyWordSynth().generate(text, mode=mode, bias=bias, rng=rng)
    except Exception:
        return _font("futural").text_strokes(text)


def _valid_word(strokes: list[np.ndarray], text: str) -> bool:
    """Garbage detection for synthesized words."""
    if not strokes:
        return False
    try:
        allp = np.vstack([s[:, :2] for s in strokes])
    except Exception:
        return False
    if not np.all(np.isfinite(allp)):
        return False
    w = np.ptp(allp[:, 0])
    h = np.ptp(allp[:, 1])
    n = max(len(text), 1)
    if w > 3.0 * n + 1 or h > 8.0 or np.abs(allp).max() > 200:
        return False
    return not (w + h < 1e-6 and any(c.isalnum() for c in text))


# ----------------------------------------------------------------------------- realize
def _unit_rng(seed: int, page: int, uid: str) -> np.random.Generator:
    h = int.from_bytes(hashlib.blake2b(f"{page}:{uid}".encode(), digest_size=8).digest(), "big")
    return np.random.default_rng([abs(int(seed)) & 0xFFFFFFFF, h])


class _Ctx:
    def __init__(self, res: Resources, cfg: RealizeConfig, params: RealismParams):
        self.res, self.cfg, self.params = res, cfg, params
        self.fallbacks: dict[str, int] = {}
        self.recorded_words = 0
        self.composed_words = 0
        self.clusters = 0
        self.mixed_words = 0
        self.font_words = 0
        self.missing_letters: set[str] = set()
        self.prev_word: dict[str, tuple[float, float, float, bool]] = {}
        self.right_limit = float("inf")
        self.edits: dict[str, int] = {}
        self.marked: set[str | None] = set()

    def note(self, key: str) -> None:
        self.fallbacks[key] = self.fallbacks.get(key, 0) + 1

    @property
    def kw(self) -> dict:
        p = self.params
        base = p.pen_speed_mm_s if self.cfg.speed_from_stats else StyleStats().pen_speed_mm_s
        return dict(
            base_speed=base,
            speed_std=p.pen_speed_std_mm_s,
            has_pressure=p.has_pressure,
            pressure_mean=p.pressure_mean,
        )


def realize(
    page_model: PageModel, resources: Resources, cfg: RealizeConfig | None = None
) -> InkDocument:
    """Turn a PageModel into pen strokes. Deterministic for a given ``cfg.seed``."""
    cfg = cfg or RealizeConfig()
    params = RealismParams.from_stats(resources.stats, cfg.mode)
    rng = np.random.default_rng(cfg.seed)
    ctx = _Ctx(resources, cfg, params)

    pages = [apply_layout_realism(p, params, rng) if cfg.realism else p for p in page_model.pages]
    total = sum(len(p.units) for p in pages)
    ordinal = 0
    decoded_lines = 0
    false_starts = 0
    out_pages: list[InkPage] = []
    for pi, page in enumerate(pages):
        ink = InkPage(page.width_mm, page.height_mm, [], page.ruling)
        ctx.prev_word = {}
        ctx.right_limit = max(
            [u.box.x1 for u in page.units if u.kind == "word"], default=page.width_mm
        )
        ordered = sorted(page.units, key=lambda u: u.order)
        ctx.marked = {u.group for u in ordered if "edit" in u.attrs}
        page_start = ordinal
        axes: dict[str, list[tuple[int, float]]] = {}
        if cfg.realism:
            for unit in ordered:
                if not (unit.group or "").startswith("plot:") or unit.path is None:
                    continue
                if unit.identity in {"axis-x", "axis-y"}:
                    dim = 1 if unit.identity == "axis-x" else 0
                    axes.setdefault(unit.group or "", []).append((dim, unit.path[0, dim]))
        for u in ordered:
            urng = _unit_rng(cfg.seed, pi, u.id)
            if u.kind == "curve" and u.group in axes and u.path is not None:
                sweep = _unit_rng(cfg.seed, pi, "sweep:" + u.id)
                u.path = freehand_curve(u.path, sweep, cfg.mode, axes[u.group])
            try:
                strokes = _realize_unit(u, urng, ctx)
            except Exception as e:
                warnings.warn(f"unit {u.id} ({u.kind} {u.identity!r}) failed: {e}", stacklevel=2)
                ctx.note("unit_failed")
                strokes = []
            if cfg.realism and strokes:
                prog = ordinal / max(total - 1, 1)
                strokes = apply_fatigue(strokes, prog, params, urng)
            ordinal += 1
            ink.strokes.extend(strokes)
        if resources.decoder is not None:
            decoded_lines += resources.decoder.decode(page.units, ink.strokes, params.x_height_mm)
        if cfg.realism or ctx.marked:
            original = {u.id: u for u in page_model.pages[pi].units}
            by_id: dict[str | None, list[PenStroke]] = {}
            for stroke in ink.strokes:
                by_id.setdefault(stroke.unit_id, []).append(stroke)
            effects = cfg.messiness
            active = any(vars(effects).values())
            positions = {u.id: page_start + i for i, u in enumerate(ordered)}
            rebuild = False
            for group, run in groupby(ordered, key=lambda unit: unit.group):
                if not (group or "").startswith("text"):
                    continue
                units = list(run)
                if any(u.kind != "word" or u.id not in by_id for u in units):
                    continue
                first = original[units[0].id]
                xh = _xh(first, ctx)
                pitch = page.ruling.line_spacing_mm if page.ruling else 3 * xh
                rhythm_rng = _unit_rng(cfg.seed, pi, "rhythm:" + first.id)
                manual = group in ctx.marked
                mark = (
                    prose_rhythm(
                        [[s.points for s in by_id[u.id]] for u in units],
                        _baseline(first),
                        xh,
                        pitch,
                        params,
                        rhythm_rng,
                        false_starts=not effects.corrections and not manual,
                    )
                    if cfg.realism
                    else None
                )
                if active and cfg.realism:
                    roughen_line(
                        [by_id[u.id] for u in units],
                        _baseline(first),
                        xh,
                        pitch,
                        positions[first.id] / max(1, total - 1),
                        Messiness(0, effects.drift, effects.speed, effects.ink)
                        if manual
                        else effects,
                        _unit_rng(cfg.seed, pi, "mess:" + first.id),
                        ctx.edits,
                    )
                    rebuild = True
                if manual:
                    marked_edits(
                        [by_id[u.id] for u in units],
                        units,
                        _baseline(first),
                        xh,
                        _unit_rng(cfg.seed, pi, "marked:" + first.id),
                        ctx.edits,
                    )
                    rebuild = True
                if mark is not None:
                    index, path = mark
                    u = units[index]
                    by_id[u.id][:0] = _pen(fit.to4([path]), u, rhythm_rng, ctx)
                    rebuild = True
                    false_starts += 1
            if rebuild:
                ink.strokes = [s for strokes in by_id.values() for s in strokes]
        out_pages.append(ink)
    meta = dict(page_model.meta)
    meta.update(
        seed=cfg.seed,
        mode=cfg.mode,
        realism=cfg.realism,
        pen_width_mm=cfg.pen_width_mm,
        fallbacks=dict(ctx.fallbacks),
        recorded_words=ctx.recorded_words,
        composed_words=ctx.composed_words,
        clusters=ctx.clusters,
        decoded_lines=decoded_lines,
        false_starts=false_starts,
        edits=ctx.edits,
        mixed_words=ctx.mixed_words,
        font_words=ctx.font_words,
        missing_letters=sorted(ctx.missing_letters),
    )
    return InkDocument(out_pages, meta)


def _realize_unit(u: Unit, rng: np.random.Generator, ctx: _Ctx) -> list[PenStroke]:
    if u.kind == "word":
        if not u.identity.strip():
            return []
        return _word(u, rng, ctx)
    if u.kind == "symbol":
        out = _symbol(u, rng, ctx)
        g = u.group or ""
        if g.startswith("text") and out:
            r = max(float(np.max(ps.points[:, 0])) for ps in out)
            ctx.prev_word[g] = (u.box.x, r, u.box.x1, False)
        return out
    if u.kind == "component":
        return _component(u, rng, ctx)
    if u.kind in ("line", "curve"):
        if u.path is None or len(u.path) < 2:
            return []
        return _style(fit.to4([np.asarray(u.path, float)[:, :2]]), u, rng, ctx, kind=u.kind)
    return []


def _pen(arrs: list[np.ndarray], u: Unit, rng, ctx: _Ctx) -> list[PenStroke]:
    return [fit.make_pen(a, u.id, rng=rng, **ctx.kw) for a in arrs if len(a)]


def _style(
    arrs: list[np.ndarray],
    u: Unit,
    rng,
    ctx: _Ctx,
    kind: str | None = None,
    min_len: float = MIN_STYLE_MM,
) -> list[PenStroke]:
    """Pass ideal page-space geometry through the LineStyler.

    Strokes shorter than ``min_len`` mm stay as they are: wobble/overshoot/hooks are tuned for
    long lines and mangle glyph-sized strokes."""
    styler = ctx.res.line_styler
    out: list[PenStroke] = []
    for a in arrs:
        pts = a[:, :2]
        length = float(np.linalg.norm(np.diff(pts, axis=0), axis=1).sum()) if len(pts) > 1 else 0.0
        if styler is None or length < min_len or len(pts) < 2:
            out.extend(_pen([a], u, rng, ctx))
            continue
        k = kind or ("line" if len(pts) <= 2 else "curve")
        for ps in styler.render(pts, rng=rng, kind=k):
            out.append(fit.complete_pen(ps, u.id, rng=rng, **ctx.kw))
    return out


def _xh(u: Unit, ctx: _Ctx) -> float:
    return float(u.attrs.get("x_height_mm") or ctx.params.x_height_mm)


def _baseline(u: Unit) -> float:
    return u.baseline_y if u.baseline_y is not None else u.box.y + 0.75 * u.box.h


def _context(u: Unit, ctx: _Ctx) -> dict[str, str]:
    c = {str(k): str(v) for k, v in (u.attrs.get("context") or {}).items()}
    c.setdefault("mode", ctx.cfg.mode)
    return c


def _compose_letters(text: str, rng, ctx: _Ctx, edit_rng=None) -> list[np.ndarray] | None:
    """Use explicit character tags, never the approximate cuts of prose alignment."""
    from hwclone.model.bank import UnitBank
    from hwclone.model.word_synth import HersheyWordSynth

    bank = ctx.res.units
    if not isinstance(bank, UnitBank) or not isinstance(ctx.res.word_synth, HersheyWordSynth):
        return None
    required = {"origin": "tag"}
    if not text.isascii() or not text.isalpha():
        return None
    pieces = []
    pos = 0
    while pos < len(text):
        piece = text[pos]
        if bank.lettering != "letters":
            for length in range(min(4, len(text) - pos), 1, -1):
                candidate = text[pos : pos + length]
                if bank.has(candidate, "cluster", require=required):
                    piece = candidate
                    break
        pieces.append(piece)
        pos += len(piece)
    missing = {c for c in pieces if len(c) == 1 and not bank.has(c, "char", require=required)}
    ctx.missing_letters.update(missing)
    if all(c in missing for c in pieces):
        return None
    cursor = 0.0
    output = []
    i = 0
    for c in pieces:
        end = i + len(c)
        context = {
            "mode": ctx.cfg.mode,
            "prev": text[i - 1] if i else "^",
            "next": text[end] if end < len(text) else "$",
        }
        if bank.lettering == "clusters":
            context = {"mode": ctx.cfg.mode}
        glyph: list[np.ndarray] | None
        if c in missing:
            glyph = fit.to4(_hershey_word(c, rng, ctx.cfg.mode, ctx.cfg.bias))
        else:
            glyph = bank.sample(
                c, "char" if len(c) == 1 else "cluster", context=context, rng=rng, require=required
            )
        if not glyph or not _valid_word(glyph, c):
            return None
        x0, y0, x1, y1 = fit.bbox(glyph)
        if y1 - y0 < 0.08:
            return None
        # Whole-line normalization leaves large vertical offsets on tilted
        # pages. Register each letter by its body and preserve the pen paths.
        bottom = -0.60 if any(ch in "gjpqy" for ch in c) else 0.0
        top = (
            1.65 if any(ch.isupper() or ch in "bdfhijkl" for ch in c) else 1.4 if "t" in c else 1.0
        )
        ideal = (top - bottom) / (y1 - y0)
        scale = float(np.clip(1.0, 0.85 * ideal, 1.15 * ideal))
        advance = (x1 - x0) * scale
        if advance > 2.5 * len(c):
            return None
        # Trace over a writer's actual n/a before finishing an h/o. Work in
        # the known glyph box rather than guessing letter cuts in whole words.
        if (
            edit_rng is not None
            and c in ("h", "o")
            and edit_rng.random() < (0.012 * ctx.cfg.messiness.corrections**2)
        ):
            wrong = "n" if c == "h" else "a"
            if bank.has(wrong, "char", require=required):
                trace = fit.to4(
                    bank.sample(wrong, "char", context=context, rng=edit_rng, require=required)
                    or []
                )
                if trace and _valid_word(trace, wrong):
                    lx, ly, rx, ry = fit.bbox(trace)
                    if min(rx - lx, ry - ly) > 0.05:
                        height = (y1 - y0) * (
                            edit_rng.uniform(0.55, 0.68)
                            if c == "h"
                            else edit_rng.uniform(0.86, 1.04)
                        )
                        shift = edit_rng.uniform(-0.065, 0.065) * (x1 - x0)
                        shear = edit_rng.uniform(-0.1, 0.1)
                        for a in trace:
                            a[:, 0] = x0 + (a[:, 0] - lx) * (x1 - x0) / (rx - lx)
                            a[:, 1] = y0 + (a[:, 1] - ly) * height / (ry - ly)
                            a[:, 0] += shift + shear * (a[:, 1] - y0)
                        glyph = trace + glyph
                        key = f"{wrong}_to_{c}"
                        ctx.edits[key] = ctx.edits.get(key, 0) + 1
                        edit_rng = None
        for a in glyph:
            a[:, 0] = (a[:, 0] - x0) * scale + cursor
            a[:, 1] = (a[:, 1] - y0) * scale + bottom
            output.append(a)
        gap = bank.gaps.get(text[end - 1 : end + 1], bank.gaps.get(c[-1], bank.gaps.get("", 0.16)))
        cursor += max(advance, 0.20) + gap
        i = end
    ctx.clusters += sum(len(c) > 1 for c in pieces)
    if missing:
        ctx.mixed_words += 1
    else:
        ctx.composed_words += 1
    return output


def _word(u: Unit, rng, ctx: _Ctx) -> list[PenStroke]:
    strokes = None
    source = ctx.res.units
    text = u.identity
    suffix = ""
    if source is not None and not source.has(text, "word"):
        # Prompt alignment excludes sentence punctuation, while the layout
        # keeps it attached to the word. Preserve both the ink and the mark.
        stem = text.rstrip(".,;:!?")
        if stem.isalpha():
            suffix = text[len(stem) :]
            text = stem
    if source is not None and source.has(text, "word"):
        recorded = source.sample(text, "word", context=_context(u, ctx), rng=rng)
        if recorded and _valid_word(recorded, text):
            strokes = fit.to4(recorded)
            ctx.recorded_words += 1
    if strokes is None and source is not None:
        edit_rng = None
        if (
            ctx.cfg.realism
            and ctx.cfg.messiness.corrections
            and u.group not in ctx.marked
            and (u.group or "").startswith("text")
        ):
            edit_rng = _unit_rng(ctx.cfg.seed, 0, "overwrite:" + u.id)
        strokes = _compose_letters(text, rng, ctx, edit_rng)
    if strokes and suffix:
        marks = fit.to4(_hershey_word(suffix, rng, ctx.cfg.mode, ctx.cfg.bias))
        if marks:
            dx = fit.bbox(strokes)[2] + 0.14 - fit.bbox(marks)[0]
            for a in marks:
                a[:, 0] += dx
            strokes.extend(marks)
    if strokes is None:
        strokes = _generate_word(u, rng, ctx)
    if not strokes:
        return []
    page = fit.fit_text(
        strokes,
        x0=u.box.x,
        baseline_y=_baseline(u),
        x_height_mm=_xh(u, ctx),
        box_w=u.box.w,
        slant_rad=float(u.attrs.get("slant_rad", 0.0)),
    )
    page = _enforce_gap(page, u, ctx)
    return _pen(page, u, rng, ctx)


def _generate_word(u: Unit, rng, ctx: _Ctx) -> list[np.ndarray]:
    from hwclone.model.word_synth import HersheyWordSynth

    cfg = ctx.cfg
    strokes: list[np.ndarray] | None
    try:
        strokes = fit.to4(
            ctx.res.word_synth.generate(u.identity, mode=cfg.mode, bias=cfg.bias, rng=rng)
        )
        if not _valid_word(strokes, u.identity):
            strokes = None
    except Exception as e:  # SynthesisFailed or anything else
        log.debug("word synth failed for %r: %s", u.identity, e)
        strokes = None
    if strokes is None:
        ctx.note("word_hershey")
        try:
            strokes = fit.to4(_hershey_word(u.identity, rng, cfg.mode, cfg.bias))
        except Exception:
            strokes = []
        if not strokes:
            ctx.note("word_failed")
            return []
        ctx.font_words += 1
    elif isinstance(ctx.res.word_synth, HersheyWordSynth):
        ctx.font_words += 1
    return strokes


def _enforce_gap(page: list[np.ndarray], u: Unit, ctx: _Ctx) -> list[np.ndarray]:
    """Normalise the ink gap between consecutive words of a text line.

    Layout widths come from bank/default metrics and need not match the drawn ink (Hershey
    fallback, learned words), so layout gaps can vanish or double. After a word, the left ink
    edge is placed at ``prev_right + clip(layout_gap, 0.8, 1.5) * word_gap`` (word gap scaled by
    this line's x-height); after a non-word unit (inline symbol) only the minimum applies.
    If the word then leaves the text area it is compressed in x (not below 70 %)."""
    g = u.group or ""
    if not g.startswith("text"):
        return page
    prev = ctx.prev_word.get(g)
    left = min(float(a[:, 0].min()) for a in page)
    right = max(float(a[:, 0].max()) for a in page)
    if prev is not None and u.box.x >= prev[0]:
        wg = ctx.params.word_gap_mm * _xh(u, ctx) / max(ctx.params.x_height_mm, 1e-6)
        lay = u.box.x - prev[2]
        # previous unit was a word and nothing (e.g. inline math) sits between them in the
        # layout: follow the layout gap within sane limits
        adjacent = prev[3] and lay <= 2.5 * wg
        if adjacent:
            gap = float(np.clip(lay, 0.8 * wg, 1.5 * wg))
            target = prev[1] + gap
        else:
            target = prev[1] + 0.7 * wg
        if left < target or (adjacent and left != target):
            dx = target - left
            for a in page:
                a[:, 0] += dx
            left, right = left + dx, right + dx
            if right > ctx.right_limit and right > left:
                f = max((ctx.right_limit - left) / (right - left), 0.7)
                for a in page:
                    a[:, 0] = left + (a[:, 0] - left) * f
                right = left + (right - left) * f
    ctx.prev_word[g] = (u.box.x, right, u.box.x1, True)
    return page


def _symbol(u: Unit, rng, ctx: _Ctx) -> list[PenStroke]:
    ch = u.identity
    strokes, styled = None, False
    src = ctx.res.units
    if src is not None:
        try:
            kinds = ["symbol"]
            if len(ch) == 1 and ch.isascii() and ch.isalnum():
                kinds.append("char")  # D-20: single letters/digits may only exist as char variants
            for kind in kinds:
                # D-57: the char fallback may only use tag-derived variants
                kw: dict = {"require": {"origin": "tag"}} if kind == "char" else {}
                try:
                    ok = src.has(ch, kind, **kw)
                except TypeError:  # source without `require` support
                    ok, kw = src.has(ch, kind), {}
                if ok:
                    strokes = fit.to4(
                        src.sample(ch, kind, context=_context(u, ctx), rng=rng, **kw) or []
                    )
                    if strokes:
                        break
        except Exception as e:
            log.debug("bank symbol %r failed: %s", ch, e)
            strokes = None
    if not strokes:
        strokes, styled = fit.to4(_hershey_glyph(ch) or []), True
    if not strokes:
        strokes = fit.to4(procedural.symbol_strokes(ch) or [])
    if not strokes:
        ctx.note("symbol_box")
        warnings.warn(f"no glyph for symbol {ch!r}; drawing a box", stacklevel=2)
        strokes = fit.to4(procedural.box_strokes())
    elif styled:
        ctx.note("symbol_fallback")
    if u.attrs.get("fit") == "box" or (ch == "•" and "x_height_mm" not in u.attrs):
        page = fit.fit_box(strokes, u.box)
    else:
        page = fit.fit_symbol(
            strokes,
            u.box,
            x_height_mm=_xh(u, ctx),
            baseline_y=_baseline(u),
            slant_rad=float(u.attrs.get("slant_rad", 0.0)),
        )
    return (
        _style(page, u, rng, ctx, min_len=MIN_STYLE_SYMBOL_MM)
        if styled
        else _pen(page, u, rng, ctx)
    )


def _component(u: Unit, rng, ctx: _Ctx) -> list[PenStroke]:
    ident = u.identity
    two = procedural.is_two_terminal(ident)
    multi = ident in procedural.MULTI_TERMINAL
    if not (two or multi):
        ctx.note("component_unknown")
        warnings.warn(f"unknown component {ident!r}; drawing a box", stacklevel=2)
        page = fit.fit_box(fit.to4(procedural.box_strokes()), u.box)
        return _style(page, u, rng, ctx)

    learned = None
    src = ctx.res.units
    if src is not None:
        try:
            if src.has(ident, "component"):
                learned = fit.to4(
                    src.sample(ident, "component", context=_context(u, ctx), rng=rng) or []
                )
        except Exception as e:
            log.debug("bank component %r failed: %s", ident, e)
    box = u.box
    if two:
        canon = learned or fit.to4(procedural.two_terminal(ident))
        if ctx.cfg.realism and not learned:
            if ident == "capacitor_polar":
                tilt_sign(canon[-2:], rng, ctx.cfg.mode)
            elif ident == "vsource":
                tilt_sign(canon[-3:-1], rng, ctx.cfg.mode)
                tilt_sign(canon[-1:], rng, ctx.cfg.mode)
        a = u.attrs
        start = tuple(a["start"]) if a.get("start") is not None else (box.x, box.y + box.h / 2)
        end = tuple(a["end"]) if a.get("end") is not None else (box.x1, box.y + box.h / 2)
        page = fit.place_two_terminal(canon, start, end)
    else:
        proc, frame, anchors = procedural.multi_terminal(ident)
        proc4 = fit.to4(proc)
        if learned:
            # squeeze the recorded drawing into the procedural drawing's bounding box so that the
            # documented anchors remain valid
            px0, py0, px1, py1 = fit.bbox(proc4)
            lx0, ly0, lx1, ly1 = fit.bbox(learned)
            sx = (px1 - px0) / max(lx1 - lx0, 1e-6)
            sy = (py1 - py0) / max(ly1 - ly0, 1e-6)
            canon = []
            for s in learned:
                b = s.copy()
                b[:, 0] = px0 + (s[:, 0] - lx0) * sx
                b[:, 1] = py0 + (s[:, 1] - ly0) * sy
                canon.append(b)
        else:
            canon = proc4
            if ctx.cfg.realism and ident == "opamp":
                tilt_sign(canon[-3:-1], rng, ctx.cfg.mode)
                tilt_sign(canon[-1:], rng, ctx.cfg.mode)
        page = fit.place_multi(
            canon,
            frame,
            anchors,
            box,
            float(u.attrs.get("rotation_deg", 0.0) or 0.0),
            u.attrs.get("anchors"),
        )
    if learned:
        return _pen(page, u, rng, ctx)
    ctx.note("component_procedural")
    return _style(page, u, rng, ctx)
