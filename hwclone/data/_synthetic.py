"""Tiny parametric "handwriting" generator used by the data/align tests.

Not a realistic writer: letters are ellipses, stems, arches and dots with known geometry so tests
can check recovered slant / x-height / speed / character boundaries. (The realistic synthetic
writer lives in ``hwclone.synth``.)
"""

from __future__ import annotations

from typing import Any

import numpy as np

STEM = set("bdhklft")
ARCH = set("nmhru")
DESC = set("gpqyj")
DOTS = set("ij")
WIDTH = {"i": 0.2, "l": 0.2, "j": 0.3, "t": 0.5, "f": 0.5, "r": 0.6, "m": 1.3, "w": 1.2}


def _ellipse(cx: float, cy: float, rx: float, ry: float, n: int = 24) -> np.ndarray:
    a = np.linspace(0, 2 * np.pi, n)
    return np.column_stack([cx + rx * np.cos(a), cy + ry * np.sin(a)])


def _line(p: tuple[float, float], q: tuple[float, float], n: int = 12) -> np.ndarray:
    return np.column_stack([np.linspace(p[0], q[0], n), np.linspace(p[1], q[1], n)])


def glyph(ch: str) -> tuple[list[np.ndarray], float]:
    """Strokes (y up, baseline 0, x-height 1, left edge 0) and the glyph width."""
    w = WIDTH.get(ch, 0.8)
    strokes: list[np.ndarray] = []
    if ch in STEM:
        strokes.append(_line((0.0, 0.0), (0.0, 2.0)))
        if ch in "bdh":
            strokes.append(_ellipse(0.4, 0.5, 0.4, 0.5) if ch != "h" else _line((0, 1), (0.8, 0)))
        elif ch == "t":
            strokes.append(_line((-0.2, 1.0), (0.3, 1.0), 6))
    elif ch in ARCH:
        strokes.append(_line((0.0, 0.0), (0.0, 1.0)))
        t = np.linspace(0, np.pi, 14)
        strokes[-1] = np.vstack(
            [strokes[-1], np.column_stack([w / 2 - w / 2 * np.cos(t), 1.0 + 0.0 * t])[1:]]
        )
        strokes.append(_line((w, 1.0), (w, 0.0)))
    elif ch in DOTS:
        strokes.append(_line((0.0, 0.0), (0.0, 1.0)))
        strokes.append(np.array([[0.0, 1.6], [0.03, 1.62]]))
    elif ch == " ":
        return [], 0.0
    else:
        strokes.append(_ellipse(w / 2, 0.5, w / 2, 0.5))
    if ch in DESC:
        strokes.append(_line((w, 1.0), (w, -0.8), 16))
    return strokes, w


def write_text(
    text: str,
    *,
    slant_deg: float = 0.0,
    speed: float = 1.0,
    dt: float = 0.01,
    letter_gap: float = 0.15,
    word_gap: float = 0.9,
    xh_mm: float = 1.0,
    x0: float = 0.0,
    baseline: float = 0.0,
    t0: float = 0.0,
    pen_up_s: float = 0.1,
) -> tuple[list[np.ndarray], list[int], list[tuple[float, float]]]:
    """Write ``text`` as canonical-ish strokes ``(N,4)`` ``[x, y(up), t_s, nan]``.

    Units: ``xh_mm`` scales everything; ``speed`` is in units/s (so mm/s when ``xh_mm`` is the
    unit). Returns ``(strokes, char_index_per_stroke, char_x_extents)``; spaces own no strokes.
    """
    k = np.tan(np.deg2rad(slant_deg))
    strokes: list[np.ndarray] = []
    owner: list[int] = []
    extents: list[tuple[float, float]] = []
    x = x0
    t = t0
    for ci, ch in enumerate(text):
        if ch == " ":
            x += word_gap * xh_mm
            extents.append((x, x))
            continue
        gs, w = glyph(ch)
        start = x
        for g in gs:
            pts = g * xh_mm
            seg = np.hypot(*np.diff(pts, axis=0).T)
            arc = np.concatenate([[0], np.cumsum(seg)])
            dur = max(arc[-1] / (speed * xh_mm) if arc[-1] > 0 else dt, dt)
            n = max(2, int(round(dur / dt)) + 1)
            grid = np.linspace(0, arc[-1], n)
            px = np.interp(grid, arc, pts[:, 0])
            py = np.interp(grid, arc, pts[:, 1])
            tt = t + np.linspace(0, dur, n)
            s = np.column_stack([x + px + k * py, baseline + py, tt, np.full(n, np.nan)])
            strokes.append(s)
            owner.append(ci)
            t = tt[-1] + pen_up_s
        extents.append((start, x + w * xh_mm))
        x += (w + letter_gap) * xh_mm
    return strokes, owner, extents


def make_export(
    lines: list[str] | None = None,
    *,
    xh_mm: float = 2.6,
    slant_deg: float = 8.0,
    speed_mm_s: float = 30.0,
    line_spacing_mm: float = 9.0,
    px_per_mm: float = 4.0,
    mode: str = "normal",
    kind: str = "prose",
    drift_mm: float = 0.0,
    seed: int = 0,
    extra_strokes: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Schema-valid export dict: one session, one sample of ruled text lines (px, y down)."""
    lines = lines or ["hello world again", "pen stroke test"]
    rng = np.random.default_rng(seed)
    strokes_px: list[dict[str, Any]] = []
    first_base_px = 30.0 * px_per_mm
    t = 0.0
    sid = 0
    for li, text in enumerate(lines):
        base_mm = 30.0 + li * line_spacing_mm
        words = text.split(" ")
        x = 20.0
        for w in words:
            ss, _, ext = write_text(
                w,
                slant_deg=slant_deg,
                speed=speed_mm_s / xh_mm,
                xh_mm=xh_mm,
                x0=x,
                baseline=0.0,
                t0=t,
            )
            wb = base_mm + (rng.normal(0, drift_mm) if drift_mm else 0.0)
            for s in ss:
                pts = [
                    (float(a * px_per_mm), float((wb - b) * px_per_mm), float(c * 1000.0), 0.5)
                    for a, b, c, _ in s
                ]
                strokes_px.append(
                    {"id": sid, "pointer_type": "pen", "points": pts, "pressure_reported": False}
                )
                sid += 1
            t = ss[-1][-1, 2] + 0.25
            x = ext[-1][1] + 2.2 * xh_mm
    for ex in extra_strokes or []:
        ex = dict(ex)
        ex["id"] = sid
        sid += 1
        strokes_px.append(ex)
    prompt: dict[str, Any] = {"text": " ".join(lines), "source": "synthetic"}
    if kind == "prose":
        prompt["lines"] = list(lines)
    sample: dict[str, Any] = {
        "id": "s0",
        "created_at": "2026-01-01T00:00:00Z",
        "kind": kind,
        "prompt": prompt,
        "strokes": strokes_px,
    }
    if kind == "free":
        sample["transcript"] = " ".join(lines)
    return {
        "schema_version": "1.0.0",
        "exported_at": "2026-01-01T00:00:00Z",
        "app_version": "test",
        "sessions": [
            {
                "id": "sess0",
                "started_at": "2026-01-01T00:00:00Z",
                "writer_id": "me",
                "device": {
                    "user_agent": "pytest",
                    "screen_w_px": 1200,
                    "screen_h_px": 800,
                    "device_pixel_ratio": 2.0,
                    "px_per_mm": px_per_mm,
                    "calibrated": True,
                },
                "stylus": "active_pen",
                "posture": "desk",
                "mode": mode,
                "palm_rejection": {"enabled": True, "max_contact_px": 30.0},
                "canvas": {
                    "width_px": 1200,
                    "height_px": 800,
                    "line_spacing_px": line_spacing_mm * px_per_mm,
                    "first_line_y_px": first_base_px,
                    "margin_left_px": 20 * px_per_mm,
                },
                "samples": [sample],
            }
        ],
    }
