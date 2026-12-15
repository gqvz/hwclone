# Command-line guide

Run these examples from the repository root. See [Studio](../README.md) for the desktop workflow and [GPU setup](gpu-worker.md) for CUDA.

## Render and simulate

CLI requirements: [uv](https://docs.astral.sh/uv/), Node.js >= 18 for MathJax.

```bash
uv sync --extra saber                                          # Python env (CPU PyTorch), editable install
npm --prefix hwclone/layout/mathjax ci   # MathJax for LaTeX layout (without it: crude fallback + warning)

# 1. Render the demo as a handwritten PDF (Hershey fallback font, ~7 s)
export OMP_NUM_THREADS=4
uv run --extra saber hwclone render examples/demo.md --pdf out/demo.pdf

# 2. Plotter path: G-code + simulated preview, then simulate / dry-run send
uv run --extra saber hwclone plot examples/demo.md --gcode out/demo.gcode --preview out/demo_preview.svg
uv run --extra saber hwclone simulate out/demo.gcode --svg out/sim.svg --png out/sim.png
uv run --extra saber hwclone send out/demo.gcode --dry-run     # validates only; opens no port
```

`plot` uses `hardware/machine.example.toml` unless you pass `--machine`. Multi-page documents write
`out.gcode`, `out.p2.gcode`, ... (same for SVG).

### Synthetic training demo (no humans, no hardware)

```bash
uv run --extra saber hwclone synth --out exports/synthetic.json --sessions 2     # schema-valid fake capture export
uv run --extra saber hwclone stats exports/synthetic.json                         # coverage + style statistics
uv run --extra saber hwclone train bank exports/synthetic.json --out runs/me      # unit bank + line style + stats
uv run --extra saber hwclone render examples/short.md --pdf out/short.pdf --model-dir runs/me

# optional: tiny synthesis-model smoke test (fake IAM-OnDB layout, ~30 s on CPU)
uv run --extra saber python -c "from hwclone.synth.iam_fake import write_fake_iam; write_fake_iam('data/iam_fake', 40)"
uv run --extra saber hwclone train pretrain --iam-root data/iam_fake --out runs/pre --steps 20 --tiny
uv run --extra saber hwclone train finetune exports/synthetic.json --ckpt runs/pre/best.pt --out runs/me --steps 10
uv run --extra saber hwclone render examples/short.md --pdf out/short_model.pdf --model-dir runs/me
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

More detail: [layout reference](layout.md).

## CLI reference

`uv run --extra saber hwclone --help` (global `-v/--verbose` shows full tracebacks).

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
