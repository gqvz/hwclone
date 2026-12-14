# hwclone Studio · v3

Learn your own handwriting from tablet recordings, then write documents in it: as a vector **PDF/SVG**, or as
**G-code for an Arduino/GRBL pen plotter** that draws it on real paper with a real pen.

Documents support Markdown prose, LaTeX math, circuits, plots and labelled vector drawings.

## Linux Studio

Install Rust stable, [uv](https://docs.astral.sh/uv/), and the Linux build dependencies
for GPUI (including a C/C++ toolchain, pkg-config, fontconfig, xkbcommon and Wayland/X11).
Use a Vulkan-capable graphics driver and a desktop portal for the file picker.
From the repository root:

```bash
uv sync --extra saber
cargo run --locked --manifest-path desktop/Cargo.toml -j 3
```

Set a writer name, choose **Import Saber**, and open a native note. Paste the exact
prompt, one line per written line. Blank text imports unlabelled ink; **Local OCR**
is optional. You can also start directly in Review as writer `me`:

```bash
desktop/target/debug/hwclone-studio notes.sba prompt.json
```

Check the stroke groups, approve correct ones, then use **Generate → Build & render**.
Studio builds a writer-specific bank, fits line style and reports how many recorded
words the document used. Unseen words can use the built-in font. Neural fine-tuning
is a separate CLI workflow. Photos are only for side-by-side visual comparison.

See [Recording and review](docs/capture.md) for diagrams, Intuos setup, storage and testing.

## Architecture

```
 Saber / evdev ──GPUI Studio──► export JSON (shared/recording.schema.json)
                              │
                 hwclone.schema.load_export  (pydantic validation)
                              │
           hwclone.data ──► LineSample (prose lines, offsets)  ──► model.train / finetune
                        ├─► StyleStats (speed, slant, drift, spacing, x-height mm)
                        └─► coverage report
           hwclone.align ─► UnitSample (tagged symbols/components/lines + aligned chars)
                              │
           hwclone.model ──► SynthesisModel (.pt) , UnitBank (.npz/.json) , LineStyle (.json)
                              │
 doc.md ──hwclone.layout──► PageModel (Units in mm)
                              │
           hwclone.realize ─► InkDocument (pen-down polylines in mm, +pressure, +speed)
                              │
             ┌────────────────┴─────────────────┐
     hwclone.render (PDF/SVG)          hwclone.plotter (G-code → simulator / GRBL sender)
```

Full contract: [PLAN.md](PLAN.md). Design decisions: [DECISIONS.md](DECISIONS.md).

## Repository layout

| Path | What |
|---|---|
| `desktop/`, `hwclone/studio.py` | Native GPUI frontend and local Python worker |
| `hwclone/schema`, `data`, `align` | Export validation, cleaning, line splitting, normalisation, stats, coverage, IAM-OnDB loader, alignment |
| `hwclone/model` | Graves-style synthesis network, training, unit bank, line style |
| `hwclone/layout` | Markdown/DSL parser, MathJax (Node) math layout, circuit and plot layout, page flow |
| `hwclone/realize`, `render` | Layout to pen strokes (routing, realism), PDF/SVG output |
| `hwclone/plotter` | Machine config, G-code generation, simulator, GRBL streaming sender, calibration patterns |
| `hwclone/synth` | Synthetic writer/exports/fake IAM data (tests and demos) |
| `hwclone/cli.py` | The `hwclone` command |
| `hardware/` | Plotter design: BOM, mechanics, electronics, firmware, calibration, settings, machine TOMLs |
| `shared/` | `recording.schema.json`, `vocab.json` (116 symbols, 20 components), `coverage_targets.json` (364 prose contexts) |
| `docs/` | Per-module documentation ([index](docs/index.md)) |
| `examples/` | `demo.md`, `short.md` |
| `tests/` | pytest suite, including optional native-note fixtures |
| [HUMAN_TODO.md](HUMAN_TODO.md) | The ordered list of things only you can do (record, train, build) |

## Quickstart (works today, no real data)

CLI requirements: [uv](https://docs.astral.sh/uv/), Node.js >= 18 for MathJax.

```bash
uv sync                                          # Python env (CPU PyTorch), editable install
cd hwclone/layout/mathjax && npm install && cd ../../..   # MathJax for LaTeX layout (without it: crude fallback + warning)

# 1. Render the demo as a handwritten PDF (Hershey fallback font, ~7 s)
export OMP_NUM_THREADS=4
uv run hwclone render examples/demo.md --pdf out/demo.pdf

# 2. Plotter path: G-code + simulated preview, then simulate / dry-run send
uv run hwclone plot examples/demo.md --gcode out/demo.gcode --preview out/demo_preview.svg
uv run hwclone simulate out/demo.gcode --svg out/sim.svg --png out/sim.png
uv run hwclone send out/demo.gcode --dry-run     # validates only; opens no port
```

`plot` uses `hardware/machine.example.toml` unless you pass `--machine`. Multi-page documents write
`out.gcode`, `out.p2.gcode`, ... (same for SVG).

### Synthetic training demo (no humans, no hardware)

```bash
uv run hwclone synth --out exports/synthetic.json --sessions 2     # schema-valid fake capture export
uv run hwclone stats exports/synthetic.json                         # coverage + style statistics
uv run hwclone train bank exports/synthetic.json --out runs/me      # unit bank + line style + stats
uv run hwclone render examples/short.md --pdf out/short.pdf --model-dir runs/me

# optional: tiny synthesis-model smoke test (fake IAM-OnDB layout, ~30 s on CPU)
uv run python -c "from hwclone.synth.iam_fake import write_fake_iam; write_fake_iam('data/iam_fake', 40)"
uv run hwclone train pretrain --iam-root data/iam_fake --out runs/pre --steps 20 --tiny
uv run hwclone train finetune exports/synthetic.json --ckpt runs/pre/best.pt --out runs/me --steps 10
uv run hwclone render examples/short.md --pdf out/short_model.pdf --model-dir runs/me
```

A tiny model trained for a few steps produces scribbles; this only proves the pipeline. `--model-dir` holds
`synthesis.pt` (optional), `bank.npz`/`bank.json`, `linestyle.json`, `style_stats.json`; anything missing falls
back to Hershey / default style.

### Import handwritten notes from Saber

For best results, give the writer the prompt first. Copy one line at a time in Saber,
leave space between lines, and export a native `.sba` archive. Save the prompt as
`prompt.json` with one entry per page, starting at 1. Use the symbols as written:

```json
{"1": ["The distance is zero.", "d(x,y) = 0 ⇔ x = y", "[x ≤ 3]"]}
```

```bash
uv run --extra saber hwclone import-saber notes.sba --text prompt.json --out exports/saber-tagged.json
```

`--text` skips OCR. Line lists preserve boundaries when the detected line count matches;
otherwise the importer estimates wrapping. Pages omitted from the JSON keep their ink
without suggestions. Use `≤` or `<=` for one inequality, and `−` for subtraction
inside an expression (`x-y` is read as a hyphenated word). Use separate pages for
diagrams, graphs and stacked fractions; the aligner reads left to right.

Without a prompt, the importer runs Microsoft's [TrOCR handwriting model](https://huggingface.co/microsoft/trocr-small-handwritten)
locally to suggest word labels. The first run downloads the model. For a downloaded checkpoint,
pass its directory with `--model`. With a CUDA-enabled PyTorch install, pass `--device cuda:0`
to run recognition on the GPU.

```bash
uv sync --extra saber
uv run --extra saber hwclone import-saber notes.sba --out exports/saber-tagged.json
```

The output is a hwclone recording export. Each word or symbol tag lists the original stroke IDs and is marked
for review. Check suggested labels and groupings before using the export with `hwclone train bank`.
The importer leaves lines untagged when it cannot match the recognized text to ink, and preserves
the strokes for review. It does not assign graph or circuit labels. Native pen pressure is preserved
when available. Saber stores no per-point timestamps in the supported archive format. Set
`--page-width-mm` if the note should use a physical width other than 210 mm.

### Tests

```bash
uv run --extra saber pytest
cargo test --locked --manifest-path desktop/Cargo.toml
```

## Document DSL

````markdown
# Heading (h1 is drawn larger than h2+)

Paragraph with inline math $e^{i\pi}+1=0$ and a \$ escaped dollar.

$$\int_0^1 x^2\,dx = \frac{1}{3}$$

```circuit
V1 in gnd 5V
R1 in out 10k
C1 out gnd 100n
```

```plot
y = sin(x); x: 0..2*pi; xlabel: t; ylabel: V
```

---pagebreak---
````

* **Prose**: ATX headings, paragraphs, list items; bold/emphasis markers are stripped. Page break: `---pagebreak---` or `\newpage`.
* **Math**: `$..$` inline (shares the text baseline), `$$..$$` display (centred). Symbols are drawn from your recorded
  variants where available, otherwise Hershey/procedural glyphs.
* **Circuit**: one component per line or `;`-separated: `<Name> <node> <node> [<node>...] [value] [@dir]`.
  Type from name prefix: R resistor, C capacitor, L inductor, D diode, LED led, Q npn (QP pnp; pins `c b e`),
  M nmos (`d g s`), U/OA opamp (`in+ in- out`), V vsource, I isource, B battery, SW switch. Node `gnd` or `0` is ground.
  Placement is automatic (schemdraw ladder heuristic); an unplaceable netlist raises a `CircuitLayoutError`.
* **Plot**: `;` or newline separated `key: value`. `y = expr` (repeatable), `x: a..b`, `y: a..b`, `xlabel`, `ylabel`,
  `title`, `grid: on|off`, `ticks: n`. Expressions use a whitelisted evaluator (no `eval`).

More detail: [docs/layout.md](docs/layout.md).

## CLI reference

`uv run hwclone --help` (global `-v/--verbose` shows full tracebacks).

| Command | Purpose | Main flags |
|---|---|---|
| `import-saber NOTE.sba` | Suggest word and symbol tags for Saber strokes | `--out`, `--text`, `--writer-id`, `--page-width-mm`, `--model`, `--device` |
| `stats EXPORTS...` | Coverage report + writing-style statistics | `--targets` (default `shared/coverage_targets.json`) |
| `render DOC` | Document to handwritten PDF/SVG | `--pdf`, `--svg`, `--model-dir`, `--paper ruled\|plain\|grid`, `--seed`, `--mode neat\|normal\|rushed`, `--bias` (default 0.6, higher = neater) |
| `plot DOC` | Document to G-code (+ preview SVG) | `--gcode` (required), `--preview`, `--machine`, `--model-dir`, `--seed`, `--mode`, `--bias`, `--feed-scale`, `--optimize-travel/--no-optimize-travel` |
| `simulate GCODE` | Pen-state/bounds check, path length, time estimate (machine inferred from the G-code header, or pass `--machine`) | `--svg`, `--png`, `--machine` |
| `send GCODE` | Stream to a GRBL plotter (simulates first; refuses on errors) | `--port`, `--baud` (115200), `--dry-run`, `--yes/-y`, `--machine` |
| `synth` | Synthetic capture export | `--out`, `--seed`, `--sessions`, `--prose`, `--math`, `--symbols`, `--diagrams`, `--free`, `--real-pressure`, `--mode` |
| `schema` | Regenerate `shared/recording.schema.json` from pydantic models | |
| `train pretrain` | Pretrain synthesis model on IAM-OnDB | `--iam-root`, `--out` (required), `--steps` (60000), `--tiny`, `--batch-size` (32), `--lr` (1e-4), `--max-lines`, `--device` |
| `train finetune EXPORTS...` | Fine-tune a checkpoint on your prose lines | `--ckpt`, `--out` (required), `--steps` (2000), `--lr` (1e-4), `--batch-size` (8), `--device`, `--freeze-first/--no-freeze-first` |
| `train bank EXPORTS...` | Unit bank + line style + style stats | `--out` (required) |

GPU: `train pretrain`/`train finetune` take `--device cpu|cuda|cuda:N|mps`. The lockfile pins the CPU torch wheel; for CUDA run
`uv pip install --reinstall torch --index-url https://download.pytorch.org/whl/cu124` (pick your CUDA version), then use
`uv run --no-sync ...` because a plain `uv sync`/`uv run` reverts it. See [docs/model.md](docs/model.md).

## Status and limitations (honest)

* **The synthesis model is untrained.** Until you pretrain on IAM-OnDB (GPU, hours) and fine-tune on your own
  recordings, words come from the Hershey fallback with jitter (readable, but clearly mechanical). Expect the
  first learned output to be mediocre; judge it and tune `--bias`/`--mode`.
* **Unit bank quality depends on your data.** Math symbols and circuit components fall back to Hershey glyphs and
  procedural drawings until you record and tag them. Isolated letters cut heuristically from prose are not used
  for math symbols (D-57).
* **Circuit auto-placement is a heuristic** (schemdraw ladder placement); complex netlists may be laid out
  awkwardly or rejected. Devices are not rotated.
* **Plotter hardware is a design, not a tested build.** Nothing has been run on real hardware. The servo pen
  lift needs a spindle-PWM GRBL fork whose maintenance status is **unverified**; documented fallbacks are the
  bdring Z-servo fork, stock GRBL 1.1h with a PWM-to-servo converter, or the Z-axis variant. Component values
  (Vref, S values, spring rates) are starting points to calibrate.
* The passive stylus gives no pressure; PDF line width uses a synthesized pressure (slower = heavier). Plotter
  Z-variant pressure follows the same synthesized values.
* The G-code simulator is an approximation of GRBL's planner (time estimates within roughly 10 %).
* Travel optimisation reorders whole units, so writing order is not reading order; use `--no-optimize-travel`
  if you need sequential order.

## Documentation

* [docs/index.md](docs/index.md): index of module docs
* [hardware/README.md](hardware/README.md): plotter design and build order
* [HUMAN_TODO.md](HUMAN_TODO.md): what you must do, in order, with time estimates
