"""Shared cross-module types (orchestrator-owned contract — do not edit without approval).

Conventions (PLAN.md §1):
- Canonical hw space: x right, y UP, baseline y=0, x-height ~1.0. Strokes are float64 (N,4)
  [x, y, t_s, p] (t_s/p may be NaN) or (N,2).
- Page space: millimetres, origin top-left, x right, y DOWN.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal, Protocol, runtime_checkable

import numpy as np

UnitKindT = Literal["word", "symbol", "component", "line", "curve"]
ModeT = Literal["neat", "normal", "rushed"]
MODES: tuple[ModeT, ...] = ("neat", "normal", "rushed")


# --------------------------------------------------------------------------- layout output
@dataclass
class Box:
    """Axis-aligned box in page mm. (x, y) = top-left, y down."""

    x: float
    y: float
    w: float
    h: float

    @property
    def x1(self) -> float:
        return self.x + self.w

    @property
    def y1(self) -> float:
        return self.y + self.h


@dataclass
class Unit:
    """One thing to be written/drawn.

    Target-fitting contract for realize:
    - kind="word" | "symbol": `identity` = text / vocab symbol char. Glyph is scaled so canonical
      x-height (1.0) == attrs["x_height_mm"] (required), canonical baseline maps to `baseline_y`,
      left edge at box.x. If the natural width exceeds box.w by >10% it is compressed in x to fit.
      Symbols from MathJax additionally carry attrs["fit"]="box": scale non-uniformly (aspect change
      ≤ 25%) so the ink bbox fills `box` (used for big operators, brackets, radicals).
    - kind="component": `identity` = vocab component id. Two-terminal parts carry attrs["start"],
      attrs["end"] = (x, y) mm terminal points: canonical (0,0)->start, (1,0)->end by a similarity
      transform. Multi-terminal parts (opamp, npn, ...) use `box` + attrs["rotation_deg"] and
      attrs["anchors"] {name: (x, y)}.
    - kind="line" | "curve": `path` (N,2) mm ideal geometry; LineStyler renders it.
    """

    id: str
    kind: UnitKindT
    identity: str
    box: Box
    baseline_y: float | None = None
    path: np.ndarray | None = None
    attrs: dict[str, Any] = field(default_factory=dict)
    group: str | None = None  # e.g. "text:line:12", "math:3", "circuit:1", "plot:0"
    order: int = 0  # writing order within the page (ascending)


@dataclass
class Ruling:
    style: Literal["ruled", "plain", "grid"] = "ruled"
    line_spacing_mm: float = 8.0
    first_line_y_mm: float = 30.0  # y of first baseline
    margin_left_mm: float = 25.0


@dataclass
class Page:
    width_mm: float
    height_mm: float
    units: list[Unit] = field(default_factory=list)
    ruling: Ruling | None = None


@dataclass
class PageModel:
    pages: list[Page]
    meta: dict[str, Any] = field(default_factory=dict)


# --------------------------------------------------------------------------- realize output
@dataclass
class PenStroke:
    """A single pen-down polyline in page mm."""

    points: np.ndarray  # (N,2) mm
    pressure: np.ndarray | None = None  # (N,) in [0,1]
    speed: np.ndarray | None = None  # (N,) mm/s, pen speed when arriving at each point
    unit_id: str | None = None


@dataclass
class InkPage:
    width_mm: float
    height_mm: float
    strokes: list[PenStroke] = field(default_factory=list)
    ruling: Ruling | None = None


@dataclass
class InkDocument:
    pages: list[InkPage]
    meta: dict[str, Any] = field(default_factory=dict)

    def to_json(self) -> str:
        def stroke(s: PenStroke) -> dict[str, Any]:
            return {
                "points": np.asarray(s.points).round(4).tolist(),
                "pressure": None
                if s.pressure is None
                else np.asarray(s.pressure).round(4).tolist(),
                "speed": None if s.speed is None else np.asarray(s.speed).round(3).tolist(),
                "unit_id": s.unit_id,
            }

        return json.dumps(
            {
                "pages": [
                    {
                        "width_mm": p.width_mm,
                        "height_mm": p.height_mm,
                        "ruling": None if p.ruling is None else asdict(p.ruling),
                        "strokes": [stroke(s) for s in p.strokes],
                    }
                    for p in self.pages
                ],
                "meta": self.meta,
            }
        )

    @classmethod
    def from_json(cls, text: str) -> InkDocument:
        d = json.loads(text)
        pages = []
        for p in d["pages"]:
            strokes = [
                PenStroke(
                    points=np.asarray(s["points"], dtype=float).reshape(-1, 2),
                    pressure=None if s["pressure"] is None else np.asarray(s["pressure"], float),
                    speed=None if s["speed"] is None else np.asarray(s["speed"], float),
                    unit_id=s.get("unit_id"),
                )
                for s in p["strokes"]
            ]
            ruling = None if p.get("ruling") is None else Ruling(**p["ruling"])
            pages.append(InkPage(p["width_mm"], p["height_mm"], strokes, ruling))
        return cls(pages, d.get("meta", {}))


# --------------------------------------------------------------------------- learned data
@dataclass
class StyleStats:
    """Statistics of the writer's recordings. Defaults are used when no data exists."""

    n_samples: int = 0
    x_height_mm: float = 2.6
    pen_speed_mm_s: float = 35.0  # median pen-down speed
    pen_speed_std_mm_s: float = 12.0
    pen_lift_s: float = 0.12  # median pen-up duration inside words
    slant_rad_mean: float = 0.10  # positive = right-leaning
    slant_rad_std: float = 0.04  # across words
    baseline_drift_mm_std: float = 0.35  # within-line baseline wander
    baseline_tilt_rad_std: float = 0.008  # per-line tilt
    word_gap_mm: float = 2.4
    word_gap_std_mm: float = 0.6
    line_spacing_mm: float = 8.0
    has_pressure: bool = False
    pressure_mean: float = 0.5
    pressure_std: float = 0.0
    per_mode: dict[str, dict[str, float]] = field(default_factory=dict)  # mode -> overrides

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2)

    @classmethod
    def from_json(cls, text: str) -> StyleStats:
        return cls(**json.loads(text))

    def save(self, path: str | Path) -> None:
        Path(path).write_text(self.to_json())

    @classmethod
    def load(cls, path: str | Path) -> StyleStats:
        return cls.from_json(Path(path).read_text())


@dataclass
class LineSample:
    """One handwritten text line, ready for the synthesis model."""

    text: str
    offsets: np.ndarray  # (T,3) float32 [dx, dy, eos], canonical units
    mode: ModeT = "normal"
    writer_id: str = "me"
    source: Literal["user", "iam", "synthetic"] = "user"
    sample_id: str | None = None
    scale_mm: float | None = None  # mm per canonical unit (x-height in mm), if known


@dataclass
class UnitSample:
    """A recorded variant of a symbol / component / char / word / line, in canonical space."""

    identity: str
    unit_type: str  # schema UnitKind
    strokes: list[np.ndarray]  # canonical (N,4) [x, y, t_s, p]
    context: dict[str, str] = field(default_factory=dict)  # prev/next char, math context, mode...
    mode: ModeT = "normal"
    sample_id: str | None = None
    scale_mm: float | None = None


# --------------------------------------------------------------------------- protocols
@runtime_checkable
class WordSynth(Protocol):
    def generate(
        self, text: str, *, mode: ModeT, bias: float, rng: np.random.Generator
    ) -> list[np.ndarray]:
        """Return canonical strokes (N,4) for `text` (a word, may include punctuation)."""
        ...


@runtime_checkable
class UnitSource(Protocol):
    def has(self, identity: str, kind: str) -> bool: ...

    def sample(
        self,
        identity: str,
        kind: str,
        *,
        context: dict[str, str] | None,
        rng: np.random.Generator,
    ) -> list[np.ndarray] | None:
        """Canonical strokes (N,4) for a symbol/component/char, or None if unknown."""
        ...


@runtime_checkable
class LineStyler(Protocol):
    def render(
        self, path_mm: np.ndarray, *, rng: np.random.Generator, kind: str = "line"
    ) -> list[PenStroke]:
        """Turn ideal geometry (N,2 mm) into hand-drawn pen strokes (may split into segments)."""
        ...
