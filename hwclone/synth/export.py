# ruff: noqa: E501
"""Synthetic capture exports: JSON documents valid against ``hwclone.schema.models.Export``."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np

from hwclone.schema.models import SCHEMA_VERSION

from . import shapes, texts
from .writer import SyntheticWriter, TagSpec, _vocab

PX_PER_MM = 3.9
CANVAS_W, CANVAS_H = 800.0, 1250.0
LINE_SPACING, FIRST_LINE_Y, MARGIN_LEFT = 56.0, 110.0, 60.0
LINE_CHARS = 38

USER_AGENT = (
    "Mozilla/5.0 (Linux; Android 13; SM-T505) AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/120.0.0.0 Safari/537.36"
)

_PREFIX = {
    "resistor": ("R", ["1k", "4.7k", "10k", "220"]),
    "capacitor": ("C", ["100n", "10u", "1u", "22p"]),
    "inductor": ("L", ["10m", "1m", "100u"]),
    "diode": ("D", ["1N4148"]),
    "led": ("LED", ["red"]),
    "lamp": ("LP", ["12V"]),
}


def wrap_lines(text: str, width: int = LINE_CHARS) -> list[str]:
    lines: list[str] = []
    cur = ""
    for w in text.split():
        if cur and len(cur) + 1 + len(w) > width:
            lines.append(cur)
            cur = w
        else:
            cur = f"{cur} {w}".strip()
    if cur:
        lines.append(cur)
    return lines


# --------------------------------------------------------------------- sample builders
def _stroke_dicts(w: SyntheticWriter) -> list[dict[str, Any]]:
    out = []
    for i, s in enumerate(w.strokes):
        pts = [
            [float(x), float(y), float(t), float(p)]
            for (x, y), t, p in zip(s.xy, s.t_ms, s.pressure, strict=True)
        ]
        out.append(
            {
                "id": i,
                "pointer_type": s.pointer,
                "points": pts,
                "pressure_reported": bool(w.real_pressure and not s.palm),
                "contact_w_px": s.contact_w,
                "contact_h_px": s.contact_h,
            }
        )
    return out


def _tag_dicts(tags: list[TagSpec]) -> list[dict[str, Any]]:
    return [
        {
            "unit_type": t.unit_type,
            "identity": t.identity,
            "stroke_ids": [int(i) for i in t.stroke_ids],
            "attrs": {k: str(v) for k, v in t.attrs.items()},
        }
        for t in tags
        if t.stroke_ids
    ]


def _maybe_palm(w: SyntheticWriter, rng: np.random.Generator, force: bool) -> None:
    if force or rng.random() < 0.3:
        w.add_palm(
            float(rng.uniform(0.5, 0.85) * CANVAS_W), float(rng.uniform(0.4, 0.8) * CANVAS_H)
        )


def _prose(w, rng, force_palm):
    n_sent = int(rng.integers(1, 3))
    idx = rng.choice(len(texts.SENTENCES), size=n_sent, replace=False)
    text = " ".join(texts.SENTENCES[i] for i in idx)
    lines = wrap_lines(text)[:7]
    text = " ".join(lines)
    w.begin_sample()
    _maybe_palm(w, rng, force_palm)
    for k, line in enumerate(lines):
        if k:
            w.lift("line")
        w.write_text(line, MARGIN_LEFT + 6, FIRST_LINE_Y + k * LINE_SPACING, width=CANVAS_W - 100)
    prompt = {"text": text, "lines": lines, "source": "synthetic"}
    return prompt, [], None


def _math(w, rng, force_palm):
    latex = texts.MATH[int(rng.integers(len(texts.MATH)))]
    w.begin_sample()
    _maybe_palm(w, rng, force_palm)
    _, tags = w.write_math(latex, MARGIN_LEFT + 30, FIRST_LINE_Y + 2 * LINE_SPACING, display=True)
    prompt = {"text": f"${latex}$", "latex": latex, "source": "synthetic"}
    return prompt, tags, None


def drawable_symbols(w: SyntheticWriter) -> list[str]:
    return [s["id"] for s in _vocab()["symbols"] if w.has_glyph(s["id"])]


def _symbols(w, rng, force_palm, pool):
    chosen = [pool[i] for i in rng.permutation(len(pool))[:10]]
    w.begin_sample()
    _maybe_palm(w, rng, force_palm)
    tags: list[TagSpec] = []
    per_row = 5
    for i, sym in enumerate(chosen):
        row, col = divmod(i, per_row)
        x = MARGIN_LEFT + 20 + col * 130
        base = FIRST_LINE_Y + row * 2 * LINE_SPACING
        ids, _ = w.write_glyph(sym, x, base, 1.4)
        if ids:
            tags.append(TagSpec("symbol", sym, ids, {}))
        w.lift("unit")
    prompt = {
        "text": "Write each symbol: " + " ".join(chosen),
        "symbols": chosen,
        "source": "synthetic",
    }
    return prompt, tags, None


def _label(w, tags, text, x, y):
    spans = w.write_text(text, x, y, scale=0.8, width=120)
    ids = sorted({i for s in spans for i in range(s.first, s.last + 1) if s.first >= 0})
    if ids:
        tags.append(TagSpec("label", text, ids, {}))
    w.lift("unit")


def _fmt(p) -> str:
    return f"{p[0]:.1f},{p[1]:.1f}"


def _circuit(w, rng, force_palm):
    top, right = rng.choice(texts.CIRCUIT_PARTS, size=2, replace=False)
    src = str(rng.choice(["vsource", "battery"]))
    xl = 140.0 + float(rng.uniform(0, 40))
    xr = xl + float(rng.uniform(340, 460))
    yt = 220.0 + float(rng.uniform(0, 40))
    yb = yt + float(rng.uniform(220, 280))
    w.begin_sample()
    _maybe_palm(w, rng, force_palm)
    tags: list[TagSpec] = []
    comps = []
    stub = 0.16

    def lerp(a, b, t):
        return (a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t)

    def side(kind, a, b, orient, label):
        s0, s1 = lerp(a, b, stub), lerp(a, b, 1 - stub)
        wid = w.draw_wire(a, s0)
        tags.append(TagSpec("line", "wire", [wid], {"orientation": orient}))
        ids = w.draw_component(kind, s0, s1)
        tags.append(
            TagSpec(
                "component",
                kind,
                ids,
                {"orientation": orient, "terminals": f"{_fmt(s0)};{_fmt(s1)}"},
            )
        )
        wid = w.draw_wire(s1, b)
        tags.append(TagSpec("line", "wire", [wid], {"orientation": orient}))
        mid = lerp(a, b, 0.5)
        if orient == "h":
            _label(w, tags, label, mid[0] - 14, mid[1] - 24)
        else:
            _label(w, tags, label, mid[0] + 28, mid[1] + 6)
        w.lift("unit")

    pre_t, vals_t = _PREFIX[str(top)]
    pre_r, vals_r = _PREFIX[str(right)]
    v_val = str(rng.choice(["5V", "9V", "12V"]))
    r1 = f"{pre_t}1"
    r2 = f"{pre_r}2"
    side(src, (xl, yb), (xl, yt), "v", "V1")
    side(str(top), (xl, yt), (xr, yt), "h", r1)
    side(str(right), (xr, yt), (xr, yb), "v", r2)
    mid = ((xl + xr) / 2, yb)
    for a, b in (((xr, yb), mid), (mid, (xl, yb))):
        wid = w.draw_wire(a, b)
        tags.append(TagSpec("line", "wire", [wid], {"orientation": "h"}))
    jid = w.draw_junction(mid)
    tags.append(TagSpec("symbol", "•", [jid], {}))
    gids = w.draw_ground(mid, 30.0)
    tags.append(TagSpec("component", "ground", gids, {"terminals": _fmt(mid)}))
    comps = [
        ("vsource" if src == "vsource" else "battery", "V1"),
        (str(top), r1),
        (str(right), r2),
        ("ground", None),
    ]
    val_t = str(rng.choice(vals_t))
    val_r = str(rng.choice(vals_r))
    netlist = f"V1 in gnd {v_val}\n{r1} in out {val_t}\n{r2} out gnd {val_r}"
    prompt = {
        "text": "Draw the circuit: a source, two parts in series and ground.",
        "source": "synthetic",
        "diagram": {
            "type": "circuit",
            "instructions": "Draw a series loop with a source on the left, parts on top and right, ground at the bottom.",
            "components": [{"type": t, "label": lb} for t, lb in comps],
            "netlist": netlist,
            "elements": [],
        },
    }
    return prompt, tags, None


def _graph(w, rng, force_palm):
    kind = str(rng.choice(texts.GRAPH_CURVES))
    ox, oy = 170.0 + float(rng.uniform(0, 30)), 470.0 + float(rng.uniform(0, 30))
    wd, ht = 440.0, 300.0
    w.begin_sample()
    _maybe_palm(w, rng, force_palm)
    tags: list[TagSpec] = []
    i = w.draw_wire((ox, oy), (ox, oy - ht))
    tags.append(TagSpec("line", "axis-y", [i], {"orientation": "v"}))
    w.lift("unit")
    i = w.draw_wire((ox, oy), (ox + wd, oy))
    tags.append(TagSpec("line", "axis-x", [i], {"orientation": "h"}))
    w.lift("unit")
    for k in range(1, 5):
        x = ox + wd * k / 5
        i = w.draw_wire((x, oy - 6), (x, oy + 6))
        tags.append(TagSpec("line", "tick", [i], {"orientation": "v"}))
        w.lift("stroke")
    for k in range(1, 4):
        y = oy - ht * k / 4
        i = w.draw_wire((ox - 6, y), (ox + 6, y))
        tags.append(TagSpec("line", "tick", [i], {"orientation": "h"}))
        w.lift("stroke")
    pts = shapes.curve_points(kind, ox, oy - ht, wd, ht)
    i = w.emit_path(pts, speed_scale=1.0, wobble_px=0.8)
    tags.append(
        TagSpec(
            "curve",
            {"sin": "sine", "parabola": "parabola", "exp": "exponential", "line": "line"}[kind],
            [i],
            {},
        )
    )
    w.lift("unit")
    _label(w, tags, "x", ox + wd + 12, oy + 6)
    _label(w, tags, "y", ox - 8, oy - ht - 16)
    prompt = {
        "text": "Draw a graph with axes, ticks and a curve.",
        "source": "synthetic",
        "diagram": {
            "type": "graph",
            "instructions": "Draw x and y axes with ticks and one curve.",
            "components": [],
            "netlist": None,
            "elements": ["axes", f"curve:{kind}", "ticks", "labels"],
        },
    }
    return prompt, tags, None


def _free(w, rng, force_palm):
    text = texts.FREE[int(rng.integers(len(texts.FREE)))]
    lines = wrap_lines(text, 34)
    w.begin_sample()
    _maybe_palm(w, rng, force_palm)
    for k, line in enumerate(lines):
        if k:
            w.lift("line")
        y = FIRST_LINE_Y + 40 + k * (LINE_SPACING + float(rng.uniform(-6, 10)))
        w.write_text(line, MARGIN_LEFT + float(rng.uniform(0, 40)), y, width=CANVAS_W - 100)
    return {"text": "Write anything you like.", "source": "user"}, [], text


# --------------------------------------------------------------------- export
def _iso(base: datetime, minutes: float) -> str:
    return (base + timedelta(minutes=minutes)).strftime("%Y-%m-%dT%H:%M:%S.000Z")


def generate_export(
    seed: int = 0,
    n_sessions: int = 1,
    n_prose: int = 4,
    n_math: int = 2,
    n_symbols: int = 2,
    n_diagrams: int = 2,
    n_free: int = 1,
    real_pressure: bool = False,
    mode: str | None = None,
) -> dict[str, Any]:
    """A synthetic capture export (dict), deterministic in ``seed``."""
    base = datetime(2025, 3, 1, 9, 0, tzinfo=UTC)
    sessions: list[dict[str, Any]] = []
    for si in range(n_sessions):
        rng = np.random.default_rng([seed, si, 7919])
        s_mode = mode or ("normal", "neat", "rushed")[si % 3]
        w = SyntheticWriter(
            seed=int(rng.integers(2**31)),
            slant_rad=float(rng.uniform(0.04, 0.2)),
            size_mm=float(rng.uniform(3.2, 3.8)),
            speed_mm_s=float(rng.uniform(35, 60)),
            jitter=float(rng.uniform(0.8, 1.2)),
            px_per_mm=PX_PER_MM,
            mode=s_mode,
            real_pressure=real_pressure,
            pointer_type="pen" if real_pressure else "touch",
        )
        pool = drawable_symbols(w)
        flat: list[tuple[str, Any]] = (
            [("prose", _prose)] * n_prose
            + [("math", _math)] * n_math
            + [("symbols", lambda *a, pool=pool: _symbols(*a, pool))] * n_symbols
            + [("diagram", [_circuit, _graph][k % 2]) for k in range(n_diagrams)]
            + [("free", _free)] * n_free
        )
        samples = []
        for k, (kind, fn) in enumerate(flat):
            prompt, tags, transcript = fn(w, rng, k == 0)
            samples.append(
                {
                    "id": f"s{si}-{kind}-{k}",
                    "created_at": _iso(base, si * 60 + k * 2),
                    "kind": kind,
                    "status": "ok",
                    "prompt": prompt,
                    "transcript": transcript,
                    "strokes": _stroke_dicts(w),
                    "tags": _tag_dicts(tags),
                }
            )
        sessions.append(
            {
                "id": f"session-{seed}-{si}",
                "started_at": _iso(base, si * 60),
                "writer_id": "synthetic",
                "device": {
                    "user_agent": USER_AGENT,
                    "model": "Galaxy Tab S6 Lite",
                    "screen_w_px": 800.0,
                    "screen_h_px": 1280.0,
                    "device_pixel_ratio": 1.5,
                    "px_per_mm": PX_PER_MM,
                    "calibrated": True,
                },
                "stylus": "active_pen" if real_pressure else "passive_capacitive",
                "posture": "desk",
                "mode": s_mode,
                "palm_rejection": {"enabled": True, "max_contact_px": 30.0},
                "canvas": {
                    "width_px": CANVAS_W,
                    "height_px": CANVAS_H,
                    "line_spacing_px": LINE_SPACING,
                    "first_line_y_px": FIRST_LINE_Y,
                    "margin_left_px": MARGIN_LEFT,
                },
                "notes": "synthetic data generated by hwclone.synth",
                "samples": samples,
            }
        )
    return {
        "schema_version": SCHEMA_VERSION,
        "exported_at": _iso(base, n_sessions * 60 + 5),
        "app_version": "synth-0.1.0",
        "sessions": sessions,
    }


def write_export(path: str | Path, **kw: Any) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(generate_export(**kw)), encoding="utf-8")
    return path
