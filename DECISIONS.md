# Decisions log

Format: **D-n — title.** Decision. *Why.* (Owner: orchestrator unless noted.)

**D-1 — Python 3.12 via uv-managed interpreter.** `requires-python >=3.11`, pinned `.python-version` 3.12.
*System Python is 3.14; PyTorch/schemdraw wheels are most reliable on 3.12.*

**D-2 — CPU-only PyTorch from the PyTorch CPU index.** *Small install, tests run anywhere; training on GPU
later only needs a different torch wheel (`device=` is a TrainConfig field).*

**D-3 — Pydantic v2 models are the single source of truth for the recording schema.** JSON Schema is generated
into `shared/recording.schema.json`; the capture app generates TS types with `json-schema-to-typescript` and
validates exports with ajv. *Python is where validation matters most (training data); one generator, two consumers.*

**D-4 — Symbol identity = the Unicode character MathJax emits.** *MathJax SVG glyphs carry `data-c` (hex code
point), so mapping layout glyphs → recorded variants is a dictionary lookup with zero translation tables.*
Minus sign is U+2212 `−` (MathJax), hyphen `-` is separate.

**D-5 — Prose prompts are shown pre-broken into lines and stored in `prompt.lines`.** The writer copies the line
breaks. *Gives exact per-line transcripts for synthesis training without a fragile text-to-ink line aligner; a
word-gap heuristic remains as fallback.*

**D-6 — Canonical handwriting space: y up, baseline 0, x-height 1.** Offsets `(dx, dy, eos)` in these units,
standardized inside the model with stored mean/std. *Makes IAM-OnDB and user data share a scale and lets realize
map to any x-height in mm with one multiply.*

**D-7 — Fallback chain when nothing is learned:** words → Hershey (futural) + jitter; symbols → Hershey glyph or
procedural; components → procedural drawing; all → line-style model. *The system must produce output with zero
data; quality improves monotonically as recordings arrive.*

**D-8 — Hershey font via PyPI `Hershey-Fonts`.** *Public-domain single-stroke outlines, ready-made parser; avoids
vendoring font data.*

**D-9 — Pixel→mm via in-app credit-card calibration (`device.px_per_mm`).** Default 96/25.4 CSS px/mm if not
calibrated. *Android CSS px are not physical; speed/size statistics need real mm.*

**D-10 — Missing pressure is NaN, not 0.5.** Pointer Events report 0.5 constant for passive styluses; capture sets
`pressure_reported=false` when pressure never varies, and the data module converts to NaN. Realize synthesizes a
mild pressure profile from speed if the PDF needs width variation. *Avoids training on a fake signal while
remaining forward-compatible with a real pen.*

**D-11 — Shared JSON resources live in `shared/`** and are located from Python via the repo root
(`Path(hwclone.__file__).parents[1] / "shared"`) with an env override `HWCLONE_SHARED`. *Monorepo, editable
install; capture imports the same files through Vite's `server.fs.allow`.*

**D-12 — CLI framework: typer.**

**D-13 — Layout units carry target geometry; realize owns all "handwriting-ness".** Layout is deterministic and
typographic; realism (drift, slant, spacing jitter, fatigue) is applied by realize. *Keeps layout testable and
lets the realism layer use learned stats.*

## Model (agent report, accepted)
**D-14 — Attention kappa increment exp(k)/25** (~25 pen points/char at init). Offsets standardized by model buffers; loss in standardized space.
**D-15 — Graves gradient clipping** (LSTM-output grads ±10, MDN-output grads ±100) plus global-norm 10.
**D-16 — Stop criterion:** attention mass on a virtual position one past the last char; `max_steps = 40·len+50`.
**D-17 — Priming** runs on `prime.text + " " + text`; only the new ink/phi columns are returned.
**D-18 — Fine-tuning freezes LSTM1 + window** by default and keeps pretraining normalization.
**D-19 — LineStyle wobble PSD `(1+(fL)^2)^(-γ/2)`**, tapered over first/last 2 mm; segment breaks only for lines > 30 mm.
**D-20 — UnitBank matches kind exactly** ("char" ≠ "symbol"); realize may query "char" as a secondary source for single letters.
**D-21 — IAM pretraining needs a GPU** (full 400×3 model ≈ 5 s/step on CPU at batch 32); documented in docs/model.md.

## Realize / render (agent report, accepted)
**D-22 — Opamp anchors follow schemdraw:** `in1` = inverting (−, top), `in2` = non-inverting (+, bottom), `out` right. DSL `U name in+ in- out` maps in+→in2, in-→in1.
**D-23 — Per-unit RNG streams** `SeedSequence([seed, blake2b(page:unit.id)])` so edits elsewhere don't reshuffle a unit's ink.
**D-24 — Slant applied in realize** as shear about the baseline (writer mean + per-word noise); canonical data is deslanted.
**D-25 — Synthesized pressure when none recorded:** slower = heavier, clipped [0.35, 0.8]; PDF width = pen·(0.6+0.8p).
**D-26 — Procedural components/fallback glyphs go through the LineStyler; learned bank strokes do not** (they are already hand-drawn).
**D-27 — Figures (circuit/plot) shift as rigid groups under realism** so wires stay attached; only math symbols misalign individually.
**D-28 — Fatigue progress = unit rank in document**, monotone.

## Plotter / hardware (agent report, accepted)
**D-29 — CoreXY, 2020 frame, 8 mm rods + LM8UU, GT2/20T (80 steps/mm @1/16).** Fixed motors, low moving mass, no gantry racking torque; MGN12 rails as upgrade.
**D-30 — TMC2208 standalone 1/16, 24 V PSU.** Near-silent and interpolated; CNC-shield M2 jumper must be removed.
**D-31 — Servo variant: spindle-PWM servo GRBL fork (M3 Sxx / M5) built with COREXY; Z variant: stock GRBL 1.1h.** Fork maintenance unverified → documented fallbacks in hardware/firmware.md.
**D-32 — Out-of-bed geometry raises BoundsError; never silently clipped.**
**D-33 — Travel optimisation reorders whole units only** (greedy NN + 2-opt); stroke order/direction preserved.
**D-34 — Strokes < 0.2 mm plotted as dots; zero-length skipped.** GRBL char-counting limit 127 bytes.
**D-35 — Simulator: trapezoidal accel + cosine junction speed** (approximation of GRBL planner, for time estimates only).

## Data / align (agent report, accepted)
**D-36 — Baseline/x-height from arc-length y-density of ink** (clipped at 1.5× median); ~10% x-height error on synthetic lines.
**D-37 — Dots (< 1 mm taps) kept as single-point (1,4) strokes.**
**D-38 — Alignment spans are half-open point ranges over offset rows**; spaces / inkless chars get empty spans. Heuristic aligner forces ink word count = transcript word count via the largest x-gaps; delayed strokes (i-dots) join the last word.
**D-39 — Symbol drills: median tag height → 1.4 canonical units** (one scale per sample); otherwise unit scale comes from the containing text line's x-height/baseline. Tagged units are not deslanted.
**D-40 — Coverage counts:** prose/free → contexts; tags → symbols/components (fallback to `prompt.symbols` for untagged drills).

## Layout (agent report, accepted)
**D-41 — MathJax layout in em (y down, baseline 0), `em_mm = x_height_mm / 0.442`**; per-glyph x-height scaled by script level. Math alphanumerics map to plain letters via Unicode decomposition. Stretchy delimiters/arrows → one symbol with `fit="box"`; `\sin`, `\text{}` → word units; rules → line units (`fraction-bar`/`vinculum`/`line`).
**D-42 — Circuit DSL pin order follows SPICE** (`Q c b e`, `M d g s`, V/B `+ −`, D anode→cathode); `OA` alias of `U`. Two-terminal parts keep a ~12 mm body with wire leads. Devices are not rotated (rotation_deg = 0). Junction dot wherever ≥3 connections meet.
**D-43 — Figures occupy whole ruled lines**; plot axes cross at the origin when in range.

## Synth / CLI (agent report, accepted)
**D-44 — Synthetic passive-stylus data uses `pointer_type="touch"`** (Android reports capacitive styli as touch), ~7 px contact; palm blobs 55–95 px to exercise rejection.
**D-45 — Multi-page outputs named `out.gcode`, `out.p2.gcode`, …** (same for SVG).
**D-46 — `hwclone send` simulates first and refuses on pen-state/bounds errors**; asks for confirmation unless `--yes`/`--dry-run`.
**D-47 — `train bank` fits LineStyle on `line`/`curve` units** (fallback: all units).
**D-48 — `jsonschema` added to the dev group** so the generated schema is validated in tests.

## Capture (agent report, accepted)
**D-49 — Skip stores `status:"skipped"` with no strokes**; skipped samples don't count toward coverage.
**D-50 — Latin letters in math are tagged `char`** (vocab has no Latin letters); realize falls back from `symbol` to `char` bank entries for single letters/digits (see D-20). Math tags carry `attrs.context` = subscript/superscript.
**D-51 — Palm rejection evaluated on pointerdown only, for `touch` pointers.**
**D-52 — A session = fixed canvas geometry + settings.** Changing canvas size, ruling, calibration or palm settings starts a new session with the same metadata on the next save; empty sessions are not exported.
**D-53 — Wikipedia: up to 5 parallel fetches, 4 s timeout, offline bank (323 original passages) on any failure.** `coverage_targets.json` follows §2.1 literally (364 contexts).
**D-54 — Ajv 2020 dialect with `strict:false`**; TS overrides `Stroke.points` to a 4-tuple (generator emits `unknown[]` for `prefixItems`).
**D-55 — Math symbols fit to the layout box, not to x-height.** Ink height = box.h (MathJax h+d), bottom-aligned, centred; flat glyphs (−, =, .) fit by width. *Recorded canonical scale for tagged symbols is unreliable; MathJax boxes are authoritative for math typography.*
**D-56 — Stats-derived realism parameters are clamped** (per-word slant std ≤ 0.04 rad, mean slant ±0.35 rad, baseline drift ≤ 0.6 mm, size var ≤ 4%), and inter-word ink gap ≥ 0.5·word_gap. *Noisy estimates from small datasets must not produce caricatures.*
**D-57 — Only tag-derived `char` variants may stand in for math symbols.** UnitSamples carry `context["origin"]` ∈ {`tag`, `align_heuristic`, `align_model`}; realize's symbol→char fallback ignores `align_heuristic` variants. *Heuristic char cuts from prose are too noisy for isolated glyphs (observed: malformed e, i, d).*

## Integration (accepted)
**D-58 — G-code carries a machine header comment** (`; hwclone-machine: variant=<servo|zaxis> ...` with pen thresholds); `simulate` infers pen-state rules from it when `--machine` is not given.
**D-59 — Word plausibility check also rejects > 4n+2 strokes and mean turning angle > 1 rad** (untrained-model scribble); real handwriting ≈ 0.3 rad.
**D-60 — Fitted LineStyle parameters are clamped** (like D-56) so noisy small datasets can't produce jagged wires.
**D-61 — CLI training defaults follow docs/model.md** (60k steps, lr 1e-4, batch 32) with `--device cpu|cuda[:N]|mps`.
