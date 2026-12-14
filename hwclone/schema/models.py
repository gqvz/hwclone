"""Recording schema — SINGLE SOURCE OF TRUTH (orchestrator-owned contract).

`python -m hwclone.schema.generate` writes `shared/recording.schema.json` from these models.

Versioning: semver string in `Export.schema_version`. Minor bumps only add optional fields.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

SCHEMA_VERSION = "1.1.0"

SampleKind = Literal["prose", "math", "symbols", "diagram", "free"]
WritingMode = Literal["neat", "normal", "rushed"]
UnitKind = Literal["char", "word", "symbol", "component", "line", "curve", "label"]


class _M(BaseModel):
    model_config = ConfigDict(extra="forbid")


class DeviceInfo(_M):
    user_agent: str
    model: str | None = Field(None, description="Free text device model, e.g. 'Galaxy Tab S6 Lite'")
    screen_w_px: float
    screen_h_px: float
    device_pixel_ratio: float
    px_per_mm: float = Field(
        96 / 25.4, gt=0, description="CSS px per mm, from in-app credit-card calibration"
    )
    calibrated: bool = False


class PalmRejection(_M):
    enabled: bool = True
    max_contact_px: float = Field(
        30.0, description="Touch-type pointers whose width or height exceed this are ignored"
    )


class CanvasInfo(_M):
    width_px: float
    height_px: float
    line_spacing_px: float = Field(description="Distance between ruled lines")
    first_line_y_px: float = Field(description="y of the first ruled (base)line")
    margin_left_px: float = 0.0


class Stroke(_M):
    id: int = Field(description="Index of the stroke within the sample, in drawing order")
    pointer_type: Literal["pen", "touch", "mouse"]
    points: list[tuple[float, float, float, float]] = Field(
        description="[x_px, y_px, t_ms, pressure]; t_ms relative to sample start; pressure 0..1"
    )
    pressure_reported: bool = Field(
        False, description="True if pressure varied during the stroke (real pressure sensor)"
    )
    contact_w_px: float | None = Field(None, description="Max PointerEvent.width seen")
    contact_h_px: float | None = Field(None, description="Max PointerEvent.height seen")
    telemetry: list[tuple[float, float, float]] | None = Field(
        None, description="Per-point raw device tilt X, tilt Y and rotation (0 if unsupported)"
    )


class Tag(_M):
    unit_type: UnitKind
    identity: str = Field(
        description="Symbol: Unicode char from shared/vocab.json; component: vocab component id; "
        "char/word/label: the text; line/curve: free description like 'axis-x', 'wire', 'sine'"
    )
    stroke_ids: list[int] = Field(min_length=1)
    attrs: dict[str, str] = Field(
        default_factory=dict,
        description="e.g. orientation=h|v, context=subscript|superscript|inline|display, "
        "terminals='x1,y1;x2,y2' (px) for components",
    )


class DiagramComponent(_M):
    type: str = Field(description="vocab component id")
    label: str | None = None


class DiagramSpec(_M):
    type: Literal["circuit", "graph"]
    instructions: str
    components: list[DiagramComponent] = Field(default_factory=list)
    netlist: str | None = Field(None, description="Circuit DSL (PLAN.md §4) when applicable")
    elements: list[str] = Field(
        default_factory=list, description="Graph elements e.g. 'axes','curve:sin','ticks','labels'"
    )


class Prompt(_M):
    text: str = Field(description="What the user was asked to write (display text)")
    lines: list[str] | None = Field(
        None, description="Prose: the line breaks the user was asked to follow"
    )
    latex: str | None = None
    symbols: list[str] | None = Field(None, description="Symbol drill identities, in order")
    diagram: DiagramSpec | None = None
    source: Literal["wikipedia", "offline", "generator", "curated", "user", "synthetic"]
    source_ref: str | None = None


class Sample(_M):
    id: str
    created_at: str = Field(description="ISO 8601")
    kind: SampleKind
    status: Literal["ok", "skipped"] = "ok"
    prompt: Prompt
    transcript: str | None = Field(None, description="Free mode: what the user typed afterwards")
    strokes: list[Stroke] = Field(default_factory=list)
    tags: list[Tag] = Field(default_factory=list)
    reviewed: bool = Field(False, description="Writer verified the complete sample and transcript")


class Session(_M):
    id: str
    started_at: str = Field(description="ISO 8601")
    writer_id: str = "me"
    device: DeviceInfo
    stylus: Literal["passive_capacitive", "active_pen", "finger", "mouse", "other"]
    posture: Literal["desk", "lap", "handheld", "standing", "other"]
    mode: WritingMode
    palm_rejection: PalmRejection = Field(default_factory=PalmRejection)
    canvas: CanvasInfo
    notes: str | None = None
    samples: list[Sample] = Field(default_factory=list)


class Export(_M):
    schema_version: str = SCHEMA_VERSION
    exported_at: str = Field(description="ISO 8601")
    app_version: str
    sessions: list[Session]
