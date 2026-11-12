# hwclone — Architecture and Interface Contract

This document is the **contract** between modules. Agents implement against it and must not
change shared interfaces (anything in §2, §3, `hwclone/types.py`, `hwclone/schema/models.py`,
`shared/*.json`) on their own. Request changes from the orchestrator.

## 0. Data flow

```
 tablet ──capture app──► export JSON (shared/recording.schema.json)
                              │
                 hwclone.schema.load_export  (pydantic validation)
                              │
           hwclone.data ──► LineSample (prose lines, offsets)  ──► model.train / finetune
                        ├─► StyleStats (speed, slant, drift, spacing, x-height mm)
                        └─► coverage report
           hwclone.align ─► UnitSample (tagged symbols/components/lines + aligned chars)
                              │
           hwclone.model ──► SynthesisModel (.pt) , UnitBank (.npz/.json) , LineStyle (.json)
                              │                         (all wrapped as hwclone.types protocols)
 doc.md ──hwclone.layout──► PageModel (Units in mm)
                              │
           hwclone.realize ─► InkDocument (pen-down polylines in mm, +pressure, +speed)
                              │
             ┌────────────────┴─────────────────┐
     hwclone.render (PDF/SVG)          hwclone.plotter (G-code → simulator / GRBL sender)
```

IAM-OnDB pretraining: `hwclone.data.iam` → `LineSample(source="iam")` → `model.train`.
Synthetic data: `hwclone.synth` emits **export JSON in the exact capture schema** and synthetic
IAM-OnDB-style XML, so every path above is testable without humans or hardware.

## 1. Coordinate systems (critical)

| Space | Units | Axes | Used by |
|---|---|---|---|
| **Capture space** | CSS px | origin top-left of canvas, x→right, y↓ | export JSON |
| **Canonical hw space** | x-height units | x→right, **y↑**, baseline at y=0, x-height ≈ 1.0 | data, align, model, bank, line-style residuals |
| **Page space** | mm | origin top-left of page, x→right, **y↓** | layout, realize output, render |
| **Machine space** | mm | GRBL work coords; mapping defined by `MachineConfig` | plotter only |

- Capture→mm: `mm = px / session.device.px_per_mm` (calibrated in app; default 96/25.4 CSS px/mm).
- Canonical→page: realize does `x_mm = x0 + s*x`, `y_mm = baseline_y - s*y` where `s = x_height_mm`.
- Strokes are numpy arrays. Canonical stroke: `float64 (N,4)` columns `[x, y, t_s, p]`;
  `t_s` seconds from the start of the unit (NaN if unknown), `p` pressure in [0,1] (NaN if unknown).
  Functions that only need geometry accept `(N,2)` or `(N,4)` and use `[:, :2]`.
- **Offsets format** (IAM/Graves compatible): `float32 (T,3)` rows `[dx, dy, eos]`, in canonical
  units (y↑), `eos=1` on the **last point of each stroke**. First row is the offset from (0,0).

## 2. Shared resources (`shared/`)

- `shared/recording.schema.json` — generated from `hwclone/schema/models.py`
  (`uv run python -m hwclone.schema.generate`). **Single source of truth = pydantic models.**
  The capture app generates `capture/src/schema.gen.ts` from it (`npm run gen:types`).
- `shared/vocab.json` — symbol + component identities (hand-written contract, see file).
  Symbol identity = the Unicode character MathJax emits (`data-c` code point) e.g. `"α"`, `"∫"`, `"+"`.
  Component identity = snake_case from `components[].id` e.g. `"resistor"`, `"opamp"`.
- `shared/coverage_targets.json` — `{ "version": 1, "repeat_target": 3, "contexts": [..] }`,
  produced by `capture/scripts/build-coverage-targets.mjs` from the offline prose bank (rule below).

### 2.1 Coverage contexts (identical in TS and Python)
Tokenize text into words = maximal runs of `[A-Za-z]`, lowercase. For word `w`:
`"^"+w[0]`, every adjacent pair `w[i]+w[i+1]`, `w[-1]+"$"`. Single-letter words emit `^a` and `a$`.
Target set = every context occurring ≥ 3 times in the offline prose bank, plus all 26 `^x` and
all 26 `x$` (x∈a..z) that occur at least once in the bank. The exact list is whatever the script
writes into `contexts`; both sides just read the file. Symbol/component targets: each
`vocab.json` symbol id and component id with `repeat_target` repetitions (symbols: 3,
components: 5). Score of a candidate prompt = Σ over its contexts of
`max(0, target - count[c])` (clamped per occurrence so repeats in the same prompt count once
per missing repetition) / sqrt(len(text)). Pick the argmax over ~5 candidates.

## 3. Python interfaces

### 3.1 `hwclone/types.py` (written by orchestrator — read it, do not edit)
Core dataclasses: `Box`, `Unit`, `Ruling`, `Page`, `PageModel`, `PenStroke`, `InkPage`,
`InkDocument`, `StyleStats`, `LineSample`, `UnitSample`, plus Protocols `WordSynth`, `UnitSource`,
`LineStyler`. JSON (de)serialization helpers live there too.

### 3.2 `hwclone.schema`
- `models.py` (orchestrator-owned): pydantic v2 `Export, Session, Sample, Prompt, Stroke, Tag,
  DiagramSpec, DeviceInfo, PalmRejection, CanvasInfo`; `SCHEMA_VERSION`.
- `validate.py`: `load_export(path_or_dict) -> Export` (raises `SchemaError` with readable message;
  accepts older minor versions), `dump_export(export, path)`.
- `generate.py`: `python -m hwclone.schema.generate` → writes `shared/recording.schema.json`.

### 3.3 `hwclone.data`
- `io.py`: `load_exports(paths: Iterable[str|Path]) -> list[Export]` (globs ok).
- `clean.py`: `clean_stroke(points_px: np.ndarray, *, min_points=2, dedupe_eps_px=0.3) -> np.ndarray|None`;
  `clean_sample(sample, session) -> list[np.ndarray]` returns strokes in **mm, y↓**, `(N,4)` `[x,y,t_s,p]`,
  dropping `touch` strokes when palm rejection was on and contact width exceeds threshold, dropping
  1-point taps only if they are not dots (keep short taps < 1 mm as dots, e.g. i/j dots).
  Pressure: if `stroke.pressure_reported` is false → `p = NaN`.
- `lines.py`: `split_lines(strokes) -> list[list[np.ndarray]]` by y-clustering of stroke y-medians
  (gap-based, robust to descenders; strokes with tall extents assigned by overlap majority).
  `assign_text(text_lines: list[str]|None, text: str, lines) -> list[str]` uses `prompt.lines`
  when counts match, else word-gap heuristic.
- `normalize.py`: `resample(stroke, spacing)`, `estimate_slant(strokes) -> rad`,
  `deslant(strokes, angle)`, `estimate_baseline_and_xheight(strokes) -> (baseline_y, x_height)`,
  `normalize_line(strokes_mm) -> (canonical_strokes, NormInfo)` (y flipped to y↑, baseline 0,
  x-height 1). `NormInfo(scale_mm, slant_rad, baseline_mm, x0_mm)`.
- `offsets.py`: `strokes_to_offsets(strokes) -> (T,3) float32`, `offsets_to_strokes(off) -> list[(N,2)]`.
- `dataset.py`: `build_line_samples(exports, *, include=("prose","free")) -> list[LineSample]`;
  `LineDataset(torch Dataset)` with padding collate: batch dict `{"offsets": (B,T,3), "offset_mask": (B,T),
  "chars": (B,U) long, "char_mask": (B,U), "mode": (B,) long}`.
- `iam.py`: `load_iam_ondb(root: Path) -> Iterator[LineSample]` (lineStrokes XML + ascii transcripts,
  standard IAM-OnDB layout), `IAM_DOWNLOAD_INSTRUCTIONS: str`.
- `stats.py`: `compute_style_stats(exports) -> StyleStats` (types.py) — writing speed (mm/s, pen-down),
  x-height mm, slant mean/std, baseline drift std per line, word gap mm, line spacing, pressure stats,
  pen-lift durations. Defaults if no data.
- `coverage.py`: `coverage_report(exports, targets_path=None) -> CoverageReport` (+ `.to_text()`),
  context counting per §2.1.

### 3.4 `hwclone.align`
- `prose.py`: `align_heuristic(line: LineSample) -> list[CharSpan]`; `align_with_model(line, model) -> list[CharSpan]`
  (argmax of attention φ per timestep → char index; monotonic smoothing). `CharSpan(index, char, start, end)`
  are point-index ranges into the line's offsets. `extract_units(line, spans, level="word"|"char") -> list[UnitSample]`.
- `tags.py`: `units_from_tags(sample, session) -> list[UnitSample]` — tagged symbols, components, lines/curves,
  normalized: symbols/chars → canonical hw space using the sample's estimated x-height (or the bbox height
  for standalone drills: symbol height := 1.4); components → horizontal canonical frame where the two main
  terminals sit at (0,0) and (1,0) when `attrs["terminals"]` known else bbox-normalized to width 1.

### 3.5 `hwclone.model`
- `alphabet.py`: `Alphabet` (printable ASCII 32..126 + `<unk>` + `<pad>`=0), `encode(str)->list[int]`.
- `synthesis.py`: `SynthesisConfig(hidden=400, layers=3, mixtures=20, window_k=10, n_modes=3, mode_emb=8, dropout=0.0)`,
  `SynthesisConfig.tiny()` (hidden=16, layers=1, mixtures=2, window_k=2). `SynthesisModel(nn.Module)`:
  Graves 2013 §5: LSTM1 + Gaussian window over one-hot chars, LSTM2..N with skip connections, MDN head
  (bivariate Gaussians + Bernoulli eos), mode embedding concatenated to every LSTM input.
  `loss(batch) -> Tensor`, `sample(text, *, mode="normal", bias=0.5, prime: LineSample|None=None,
  max_steps=None, seed=None) -> (offsets (T,3) np.float32, phi (T,U) np.float32)`.
  Offsets normalization (mean/std of dx,dy) stored in the model buffers.
- `train.py`: `TrainConfig(steps, batch_size, lr, clip, ckpt_every, out_dir, device="cpu")`;
  `train(model, train_samples, val_samples, cfg) -> Path` (best ckpt). Checkpoint = `torch.save`
  dict `{"config", "state_dict", "alphabet", "norm", "step", "kind": "synthesis"}`.
  `load_checkpoint(path) -> SynthesisModel`. `pretrain_iam(root, ...)`, `finetune(ckpt, exports, ...)`
  (low LR, optionally freeze LSTM1).
- `word_synth.py`: `ModelWordSynth(model)` implements `types.WordSynth` (generates a word, returns canonical
  strokes, with priming from stored user samples), `HersheyWordSynth()` fallback (from `hwclone.synth.hershey`).
- `bank.py`: `UnitBank` implements `types.UnitSource`; `add(UnitSample)`, `sample(identity, kind, context, rng)`
  — retrieval weighted by context match, optional blending of 2 variants (point-wise after arc-length
  resampling when stroke counts match), light augmentation (affine ±, jitter); `save(path)`/`load(path)` (`.npz` +
  sidecar JSON). `build_bank(exports) -> UnitBank`.
- `linestyle.py`: `LineStyle` dataclass (wobble PSD params, overshoot mm, end hook prob/size, speed profile
  params, segment-break prob/length) implements `types.LineStyler`; `fit_line_style(unit_samples) -> LineStyle`,
  `LineStyle.default()`, `to_json/from_json`.

### 3.6 `hwclone.layout`
- `parser.py`: `parse_document(text) -> Document` with blocks `Heading(level, runs)`, `Paragraph(runs)`,
  `MathBlock(latex)`, `CircuitBlock(src)`, `PlotBlock(src)`, `PageBreak`; runs = `TextRun(text)` | `MathRun(latex)`.
- `config.py`: `LayoutConfig(page="A4", width_mm=210, height_mm=297, margins=(20,20,20,25) # t,r,b,l,
  x_height_mm=2.6, line_spacing_mm=8.0 (=ruling), word_gap_mm=2.2, ruled=True, ...)`.
  `LayoutConfig.from_stats(StyleStats)`.
- `text.py`: `TextMetrics(char_widths: dict[str,float] in x-height units, default 0.6)` + `word_width_mm`;
  `TextMetrics.from_bank(bank)`; line breaking (greedy), headings bigger (×1.4/×1.2).
- `math.py`: `render_latex(latex, display) -> MathLayout` via Node subprocess
  `hwclone/layout/mathjax/render.mjs` (mathjax-full, SVG output, reads JSON on stdin batch → JSON out) giving
  glyphs `(identity char, box em, baseline)` and rules (fraction bars, sqrt vinculum, radical sign as glyph `√`).
  Fallback when Node/MathJax missing: linear text approximation (warn). Inline math aligned to text baseline.
- `circuit.py`: netlist DSL (§4) → schemdraw auto-placement → units: components (`kind="component"`),
  wires (`kind="line"`), junction dots (`kind="symbol", identity="•"`), labels (`kind="word"`).
- `plot.py`: plot DSL (§4) → axes/ticks (`line`), curves (`curve`), tick labels/axis labels (`word`/`symbol`).
  Expression evaluation via a whitelist AST evaluator (no `eval`).
- `engine.py`: `layout_document(doc, cfg, metrics=None) -> PageModel` — flows blocks top→bottom, paginates,
  snaps text baselines to ruling lines, figures centered.

### 3.7 `hwclone.realize`
- `realize.py`: `Resources(word_synth: WordSynth, units: UnitSource|None, line_styler: LineStyler, stats: StyleStats)`,
  `Resources.default()` (Hershey + empty bank + default line style + default stats),
  `Resources.load(model_dir)`; `RealizeConfig(bias=0.6, mode="normal", realism=True, seed=0)`;
  `realize(page_model, resources, cfg) -> InkDocument`.
  Routing: `word`→ WordSynth (fallback Hershey on failure/garbage detection); `symbol`/`component` →
  UnitSource, falling back to Hershey glyph (symbols) / procedural component drawing (components) then
  line-styled; `line`/`curve` → LineStyler. Fit to target (§3.1 Unit docstring).
- `realism.py`: `RealismParams.from_stats(StyleStats)`; `apply_layout_realism(page, params, rng)` (baseline
  drift per text line, per-word slant variation, spacing jitter, small misalignment) — operates on Units before
  stroke generation; `apply_fatigue(strokes, progress∈[0,1], params, rng)` after.
- Speed: every PenStroke gets `speed` (mm/s) from source timing when available else from `stats.pen_speed_mm_s`
  with a curvature-based slowdown.

### 3.8 `hwclone.render`
- `pdf.py`: `render_pdf(doc: InkDocument, path, *, paper="ruled"|"plain"|"grid", pen_width_mm=0.45,
  pressure_to_width=True, ink=(0.05,0.1,0.35))` — reportlab, vector, per-segment width when pressure varies.
- `svg.py`: `render_svg(doc, path=None, *, page=0, paper=...) -> str`.

### 3.9 `hwclone.plotter`
- `machine.py`: `MachineConfig` loaded from TOML (`hardware/machine.example.toml`): bed `width_mm/height_mm`,
  `page_origin_mm` (where page top-left sits in machine coords), axis flips, `pen.variant="servo"|"zaxis"`,
  `pen.up_gcode`, `pen.down_gcode` templates (format fields `{z}`, `{s}`, `{dwell_s}`), `pen.settle_ms`,
  zaxis `z_up/z_down_min/z_down_max` (pressure → depth), `feed.draw_min/draw_max/travel` (mm/min),
  `accel_mm_s2`.
- `gcode.py`: `PlotOptions(feed_scale=1.0, optimize_travel=True, page=0)`; `generate_gcode(doc, machine, opts) -> str`.
  Header `G21 G90 G17`, pen up first, `G0` travel, `G1 F…` draw; feed from stroke speed clamped; **stroke
  order inside a unit preserved**, travel optimisation only reorders whole units (greedy NN + 2-opt over unit
  entry/exit points, line/word groups optional); pen up before every G0; bounds check raises `BoundsError`.
  Comments `; unit <id>`. Ends pen up, return to origin, `M2`.
- `sim.py`: `parse_gcode(text) -> list[Move]`; `simulate(text, machine) -> SimResult(moves, draw_mm, travel_mm,
  est_time_s, pen_state_errors)` trapezoidal accel model; `sim_to_svg(result, path)`, `sim_to_png(result, path)`.
- `sender.py`: `GrblSender(port|serial_like, baud=115200, rx_buffer_size=128)`, character-counting
  streaming, `status()` via `?`, `pause()`(`!`), `resume()`(`~`), `abort()`(0x18 soft reset), alarm detection
  (`ALARM:n`, `error:n` → `GrblError` with code meaning), `dry_run=True` validates without port.

### 3.10 `hwclone.synth`
- `hershey.py`: `HersheyFont(name="futural")`, `glyph(ch) -> list[(N,2)]` canonical (baseline 0, x-height 1),
  `text_strokes(text) -> list[(N,2)]`, `advance(ch)`.
- `writer.py`: `SyntheticWriter(seed, slant, jitter, speed_mm_s, ...)` — per-writer style, contextual variants
  (ligature-ish entry/exit tweaks depending on neighbours), timing, constant pressure 0.5 (or real).
- `export.py`: `generate_export(seed=0, n_sessions=1, n_prose=4, n_math=2, n_symbols=2, n_diagrams=2, n_free=1,
  real_pressure=False) -> dict` (**valid against the schema**, prose with `prompt.lines`, tags on math/diagram).
- `iam_fake.py`: `write_fake_iam(root, n_lines)` producing IAM-OnDB directory layout for loader tests.

### 3.11 CLI (`hwclone/cli.py`, typer)
```
hwclone stats EXPORTS... [--targets shared/coverage_targets.json]
hwclone train pretrain --iam-root DIR --out runs/pre [--steps N] [--tiny]
hwclone train finetune --ckpt runs/pre/best.pt EXPORTS... --out runs/me [--steps N]
hwclone train bank EXPORTS... --out runs/me            # unit bank + line style + style stats
hwclone render DOC.md --pdf OUT.pdf [--svg OUT.svg] [--model-dir runs/me] [--paper ruled|plain|grid] [--seed N]
hwclone plot DOC.md --gcode OUT.gcode [--preview OUT.svg] [--machine hardware/machine.example.toml] [--model-dir ...]
hwclone simulate OUT.gcode --svg OUT.svg [--png OUT.png]
hwclone send OUT.gcode --port /dev/ttyUSB0 [--baud 115200] [--dry-run]
hwclone synth --out exports/synthetic.json [--seed N]
hwclone schema                                   # regenerate shared/recording.schema.json
```
`--model-dir` contains `synthesis.pt` (optional), `bank.npz`/`bank.json`, `linestyle.json`, `style_stats.json`.

## 4. Document DSL

````
# Heading
Paragraph text with inline $e^{i\pi}+1=0$ math.

$$\int_0^1 x^2\,dx = \frac{1}{3}$$

```circuit
V1 in gnd 5V
R1 in out 10k
C1 out gnd 100n
```

```plot
y = sin(x); x: 0..2*pi; xlabel: t; ylabel: V
```
````
Circuit DSL: one component per line or `;`-separated: `<Name> <node> <node> [<node>...] [value] [@dir]`.
Type from name prefix: R resistor, C capacitor, L inductor, D diode, LED led, Q npn (QP pnp), M nmos,
U/OA opamp (nodes: in+ in- out), V vsource, I isource, B battery, SW switch. Node `gnd`/`0` = ground.
Plot DSL: `;` or newline separated `key: value`; `y = expr` (repeatable for multiple curves);
`x: a..b`; `y: a..b` (optional); `xlabel`, `ylabel`, `title`, `grid: on|off`, `ticks: n`.

## 5. Capture app (`capture/`)
Vite + TypeScript (no framework; small modules), `base: './'` for GitHub Pages. Modules:
`canvas.ts` (ruled canvas, Pointer Events w/ coalesced events, single active pointer, palm heuristic
`width/height > threshold` px, cancel → drop stroke), `store.ts` (IndexedDB, `navigator.storage.persist()`),
`export.ts` (JSON export matching `schema.gen.ts`; validates with ajv against `shared/recording.schema.json`),
`prompts/{prose,math,symbols,diagrams,free}.ts`, `coverage.ts` (§2.1), `tagging.ts` (lasso/tap strokes →
assign identity from vocab), `calibrate.ts` (credit-card width → px_per_mm), `session.ts` (metadata form).
Prose prompts shown pre-broken into lines (≈ 38 chars) and stored in `prompt.lines`; the user copies line breaks.

## 6. Tests (`tests/`)
pytest, synthetic only, CPU, total runtime target < 3 min. One test file per module family
(`test_schema.py`, `test_data_*.py`, `test_align.py`, `test_model_*.py`, `test_layout_*.py`, `test_realize.py`,
`test_render.py`, `test_plotter_*.py`, `test_synth.py`, `test_cli.py`, `test_e2e.py`). Node-dependent tests
marked `@pytest.mark.node` and skipped if MathJax is not installed. Capture app: `vitest` unit tests
(coverage engine, schema export validity, stroke recording logic with synthetic PointerEvents).

## 7. Ownership (who may touch what)
| Agent | Files |
|---|---|
| capture | `capture/**`, `shared/coverage_targets.json` |
| data | `hwclone/schema/{validate,generate}.py`, `hwclone/data/**`, `hwclone/align/**`, tests for them |
| model | `hwclone/model/**`, tests for it |
| layout | `hwclone/layout/**`, tests for it |
| realize | `hwclone/realize/**`, `hwclone/render/**`, tests for them |
| plotter | `hwclone/plotter/**`, `hardware/**`, tests for them |
| synth+cli | `hwclone/synth/**`, `hwclone/cli.py`, `tests/test_synth.py`, `tests/test_cli.py`, `tests/test_e2e.py`, `tests/conftest.py` |
| orchestrator | `PLAN.md`, `DECISIONS.md`, `hwclone/types.py`, `hwclone/schema/models.py`, `shared/vocab.json`, `pyproject.toml` |

Need a new dependency? Report it; don't edit `pyproject.toml`. Each agent's own docs go in `docs/<module>.md`.
