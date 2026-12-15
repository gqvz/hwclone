# hwclone Studio · v3

Turn Markdown into handwritten notes using **your own pen strokes**. Import a
Saber notebook or write on a tablet, then export a vector PDF or SVG. The same
stroke paths can drive a pen plotter through the command line.

[Start on Linux](#linux-studio) · [Try a demo](#try-it-without-a-tablet) · [Documentation](docs/index.md) · [Results](docs/saber-evaluation.md)

![Generated study notes: area between curves, blood flow through the heart, and a binary search flowchart](docs/showcase.png)

*Experimental showcase.* The lettering uses hwclone’s writer-specific stroke bank.
The diagrams were laid out by hand with a custom script that adapted recorded
lines, loops and arrowheads. Studio accepts drawing paths; it doesn’t generate
an anatomy illustration from a text prompt. Image adapted from
[hankertrix’s Uni-Stuff](https://github.com/hankertrix/Uni-Stuff/tree/cfba6f708533aa54cb373612ac62ada563df32a9)
and shared under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/).

## Linux Studio

Studio is a native Rust [GPUI](https://www.gpui.rs/) app with a Python worker.
The default installation runs on your computer with CPU PyTorch. No GPU or
plotter is required.

Install [uv](https://docs.astral.sh/uv/), stable Rust, Node.js 18+ and npm.
GPUI needs a C/C++ toolchain, `pkg-config`, fontconfig, xkbcommon, Wayland/X11
development libraries and a Vulkan-capable driver. Use a desktop portal for
the file picker.

```bash
git clone https://github.com/gqvz/hwclone.git
cd hwclone
uv sync --locked --extra saber
npm --prefix hwclone/layout/mathjax ci
cargo run --locked --manifest-path desktop/Cargo.toml -j 3
```

### Your first page

1. **Choose a writer name.** Each writer has a separate collection of handwriting samples.
2. **Add ink.** In **Import Saber → Choose Saber note**, open a native `.sba`,
   `.sbn2` or `.sbn` file. Or use **Write & draw** with a Linux pen tablet.
   The first automatic import downloads the [TrOCR handwriting model](https://huggingface.co/microsoft/trocr-small-handwritten).
3. **Generate.** Paste the example below into **Generate** and select **Build & render**.
   **Open files** takes you to the PDF, individual SVG pages, PNG preview and source.
4. **Fill gaps.** Check the render report for missing letters. Use the **Letters**
   prompts to record them, then approve the samples in **Review**. A few missing
   capitals can affect many words.

````markdown
# A sine wave

The period of $y = \sin(x)$ is $2\pi$.

```plot
y = sin(x); x: 0..2*pi; xlabel: x; ylabel: y
```
````

See [the full example](examples/demo.md) for circuits and display equations,
or [recording and review](docs/capture.md) for tablet setup, drawing guides,
custom paths and lettering profiles.

## How it learns your handwriting

Studio keeps the original strokes behind each label. By default it looks for
a recorded word first. For an unfamiliar word it assembles reviewed letters,
using a fallback font where coverage runs out. The render report distinguishes
recorded, assembled, mixed and font-only words. You can start without training
a neural network.

Automatic recognition is selective. Words marked **Auto** are ready to use;
pending suggestions stay out of the bank. **Verify full prose** separately
enables line training and page-level style measurements. Reserve it for fully
transcribed prose pages. Photos are for visual comparison only.

On a [single-writer evaluation](docs/saber-evaluation.md), the importer processed
147 Saber archives containing 1,232 nonempty pages. In a separate 209-word
test, 67 words came from complete recordings and 142 were assembled without
font substitutions. Those counts measure sample coverage, not OCR accuracy
or visual similarity.

### Where your notes live

The default library is `$XDG_DATA_HOME/hwclone` (usually `~/.local/share/hwclone`).
Back up `notes/` to preserve recordings and review decisions. Set `HWCLONE_STUDIO`
to choose a different directory.

For a [CUDA workstation over SSH](docs/gpu-worker.md), set `HWCLONE_SSH=user@workstation`.
The selected notes, tablet recordings and document text go to that machine,
which maintains its own library. Rendered files are copied back to the desktop.

## Try it without a tablet

From the repository root, use the built-in handwriting font to test layout and
PDF export. This route needs only uv, Node.js and npm.

```bash
uv sync --locked --extra saber
npm --prefix hwclone/layout/mathjax ci
uv run --extra saber hwclone render examples/demo.md --pdf out/demo.pdf
```

To use your handwriting from Studio, append `--model-dir` followed by the
`model/` directory from a local render.

### Preview a pen plot

```bash
uv run --extra saber hwclone plot examples/demo.md --gcode out/demo.gcode --preview out/paths.svg
uv run --extra saber hwclone simulate out/demo.gcode --png out/simulation.png
```

The CLI uses [an example machine profile](hardware/machine.example.toml).
The physical plotter design is **untested**. See [hardware and calibration](hardware/README.md)
before configuring a machine. Physical Intuos capture also awaits hardware validation.

## Development

The [desktop](desktop/) communicates with the [Python worker](hwclone/studio.py)
over stdio. The document pipeline turns [Markdown and math](hwclone/layout/)
into positioned units, then [pen strokes](hwclone/realize/) in millimetres.
Both the [renderer](hwclone/render/) and [plotter](hwclone/plotter/) consume those strokes.

```bash
uv run --extra saber pytest -q
cargo test --locked --manifest-path desktop/Cargo.toml
```

[CLI guide and training examples](docs/cli.md) · [Module documentation](docs/index.md) · [Design decisions](DECISIONS.md) · [v2 web capture](https://github.com/gqvz/hwclone/tree/v2)
